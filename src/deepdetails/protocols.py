import logging
import os
import warnings
from contextlib import ExitStack
from glob import glob
from multiprocessing import Pool
from typing import Optional, Sequence, Union

import h5py
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities import move_data_to_device
from torch.utils.data import DataLoader
from tqdm import tqdm

from deepdetails.__about__ import __version__
from deepdetails.data import DynamicDataset, SequenceSignalDataset
from deepdetails.helper.attr import (
    ModelWithSummarization,
    ReducedDataset,
    ixg,
    write_scores_to_bigwigs,
)
from deepdetails.helper.preflight import preflight_check
from deepdetails.helper.prep_ds import (
    build_data_volume,
    combine_regions,
    convert_bulk_frags_to_ct_frags,
    create_empty_bigwig,
    extend_regions_from_mid_points,
    frag_file_to_bw,
    generate_gc_matched_random_regions,
    merge_fragment_files,
)
from deepdetails.helper.utils import (
    compare_dicts,
    get_trainer,
    internal_qc,
    rescaling_prediction,
    slugify,
)
from deepdetails.model.wrapper import DeepDETAILS
from deepdetails.par_description import PARAM_DESC, RescalingMode, SplitMode

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(levelname)s | %(asctime)s | %(message)s", level=logging.INFO
)
__DD_OTHERS_MAGIC = "D.D.OTHERS"

_ExportDataset = Union[SequenceSignalDataset, DynamicDataset]

# These architectural hyperparameters jointly determine the model's receptive field and
# internal cropping math (see model/deconvolution.py), which must stay in sync with the
# window/target sizes baked into the dataset at `prep-data` time.
# These are fixed to DeepDETAILS' validated defaults.
_FIXED_ARCHITECTURE_PARAMS = dict(
    n_non_dil_layers=1,
    non_dil_kernel_size=3,
    n_dil_layers=9,
    dil_kernel_size=4,
    conv1_kernel_size=21,
    profile_kernel_size=9,
)

_WINDOW_SIZE = 4096
_Y_LENGTH = 1000


def _default_export_device(
    accelerator: str, devices: Union[str, int, Sequence[int]]
) -> str:
    if accelerator == "cpu" or not torch.cuda.is_available():
        return "cpu"
    if isinstance(devices, int):
        return "cuda" if devices == -1 else f"cuda:{devices}"
    if isinstance(devices, str):
        return "cuda"
    if len(devices) == 0 or devices[0] == -1:
        return "cuda"
    return f"cuda:{devices[0]}"


def deconv(
    dataset: str,
    save_to: str,
    study_name: str,
    batch_size: int,
    num_workers: int,
    min_delta: float,
    save_preds: bool,
    chrom_cv: bool,
    earlystop_patience: int,
    max_epochs: int,
    save_top_k_model: int,
    model_summary_depth: int,
    hide_progress_bar: bool,
    accelerator: str,
    devices: Union[str, int, Sequence[int]],
    version: str,
    wandb_project: Optional[str],
    wandb_entity: Optional[str],
    gamma: float,
    wandb_upload_model: bool,
    profile_shrinkage: int,
    filters: int,
    head_layers: int,
    gru_layers: int,
    gru_dropout: float,
    redundancy_loss_coef: float,
    prior_loss_coef: float,
    rescaling_mode: Union[int, RescalingMode],
    scale_function_placement: str,
    learning_rate: float,
    betas: tuple[float, float],
    lr_step_size: int,
    lr_gamma: float,
    all_regions: bool = False,
    test_pos_only: bool = True,
    max_retry: int = 3,
    cv: Optional[tuple[str, ...]] = None,
    ct: Optional[tuple[str, ...]] = None,
    n_times_more_embeddings: int = 2,
    resume_from_ckpt: Optional[str] = None,
    loads_trunc: Optional[int] = None,
    seq_only: Optional[bool] = False,
    wandb_online: bool = False,
):
    """
    Deconvolve a bulk sequencing library with DETAILS
    """
    logger.info(
        f"Running DeepDETAILS deconvolution on sample {dataset} (software version: {__version__})"
    )
    if seq_only:
        logger.info("DeepDETAILS is running in sequence only mode")

    ds = SequenceSignalDataset(
        root=dataset,
        y_length=_Y_LENGTH,
        is_training=SplitMode.TRAIN,
        non_background_only=not all_regions,
        chromosomal_val=cv if chrom_cv else None,
        chromosomal_test=ct if chrom_cv else None,
        loads_trunc=loads_trunc,
    )
    test_ds = SequenceSignalDataset(
        root=dataset,
        y_length=_Y_LENGTH,
        is_training=SplitMode.TEST,
        chromosomal_val=cv if chrom_cv else None,
        chromosomal_test=ct if chrom_cv else None,
        non_background_only=test_pos_only,
        loads_trunc=loads_trunc,
    )
    val_ds = (
        SequenceSignalDataset(
            root=dataset,
            y_length=_Y_LENGTH,
            is_training=SplitMode.VAL,
            chromosomal_val=cv,
            chromosomal_test=ct,
            non_background_only=not all_regions,
            loads_trunc=loads_trunc,
        )
        if chrom_cv
        else None
    )
    if len(ds) == 0:
        raise ValueError("Training split is empty; check chromosome split settings")
    if len(test_ds) == 0:
        raise ValueError("Testing split is empty; check --chromosomal-testing")
    if val_ds is not None and len(val_ds) == 0:
        raise ValueError("Validation split is empty; check --chromosomal-validation")
    logger.info(f"Sample {dataset} has {ds.n_clusters} clusters/cell types")
    _aux_info = {
        "ground truth": ds.load_groundtruth,
        "acc norm": ds.has_acc_norm,
        "prior": ds.prior.dim() == 2,
    }
    logger.info(
        "Additional information in the dataset: {}".format(
            "\t".join(["{0}: {1}".format(k, v) for k, v in _aux_info.items()])
        )
    )

    train_iter = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_iter = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_iter = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False,
        )
        if val_ds is not None
        else None
    )
    # generate roughly 10 screenshots
    test_screenshots_ratio = 10 / len(test_iter)

    retry = 0
    max_retry = max(max_retry, 1)

    while retry < max_retry:
        if retry > 0:
            version_str = f"{version}-{retry}"
        else:
            version_str = version
        trainer, ver = get_trainer(
            study_name=study_name,
            save_to=save_to,
            min_delta=min_delta,
            earlystop_patience=earlystop_patience,
            max_epochs=max_epochs,
            save_top_k_model=save_top_k_model,
            hide_progress_bar=hide_progress_bar,
            model_summary_depth=model_summary_depth,
            version=version_str,
            accelerator=accelerator,
            devices=devices,
            wandb_project=wandb_project,
            wandb_entity=wandb_entity,
            wandb_upload_model=wandb_upload_model,
            wandb_online=wandb_online,
            pass_mark="",
            training_readout="val_loss" if val_iter is not None else "train_loss",
        )

        model = DeepDETAILS(
            expected_clusters=ds.n_clusters,
            filters=filters,
            profile_shrinkage=profile_shrinkage,
            head_mlp_layers=head_layers,
            **_FIXED_ARCHITECTURE_PARAMS,
            redundancy_loss_coef=redundancy_loss_coef,
            prior_loss_coef=prior_loss_coef,
            scale_function_placement=scale_function_placement,
            num_tasks=ds.n_targets,
            gru_layers=gru_layers,
            gru_dropout=gru_dropout,
            n_times_more_embeddings=n_times_more_embeddings,
            learning_rate=learning_rate,
            betas=betas,
            lr_step_size=lr_step_size,
            lr_gamma=lr_gamma,
            version=ver,
            t_x=ds.t_x,
            test_screenshot_ratio=test_screenshots_ratio,
            gamma=gamma,
            rescaling_mode=rescaling_mode,
            seq_only=seq_only,
        )

        logger.info("Start building model...")
        trainer.fit(
            model,
            ckpt_path=resume_from_ckpt,
            train_dataloaders=train_iter,
            val_dataloaders=val_iter,
        )

        logger.info("Evaluating model's performances...")
        trainer.test(model, test_iter)

        # abnormality detection
        # we expect the similarity between predictions to have a decreasing trend
        # if not, it suggests model may be collapsed
        qc_val, brc_qc_res, sum_qc_res = internal_qc(
            model.self_qc_values, model.sum_qc_metrics
        )
        # only use sum_qc_res when test steps were called
        if not model.enable_sum_qc_metrics:
            logger.warning("Bypassing sum-based QC since test loop was not triggered")
            final_sum_qc_res = True
        else:
            final_sum_qc_res = sum_qc_res
        if brc_qc_res and final_sum_qc_res:
            logger.info(f"Model passed self QC (self QC value: {qc_val})")
            break
        else:
            logger.warning(
                f"Model collapsed (self QC value: {qc_val[0]} - {brc_qc_res}; {qc_val[1]} - {sum_qc_res})"
            )
            ckpt_path = getattr(trainer.checkpoint_callback, "best_model_path", None)
            if ckpt_path is not None and os.path.exists(ckpt_path):
                logger.warning(
                    f"Deleting model file {ckpt_path} from the collapsed run"
                )
                os.remove(ckpt_path)
            logger.info("Trying to re-deconvolute...")
        retry += 1

    if save_preds:
        ckpt_path = getattr(trainer.checkpoint_callback, "best_model_path", None)
        if ckpt_path is not None and os.path.exists(ckpt_path):
            logger.info(f"Exporting predictions using checkpoint from {ckpt_path}...")
            export_results(
                DeepDETAILS,
                dataset,
                ckpt_path,
                batch_size,
                num_workers=num_workers,
                save_to=save_to,
                study_name=study_name,
                rescaling_mode=rescaling_mode,
                loads_trunc=loads_trunc,
                pos_only=test_pos_only,
                device=_default_export_device(accelerator, devices),
            )
        else:
            logger.warning(
                f"Checkpoint file {ckpt_path} doesn't exist anymore... Maybe model collapsed?"
            )


def _export_results(
    model: type[pl.LightningModule],
    dataset: _ExportDataset,
    checkpoint: str,
    batch_size: int,
    num_workers: int,
    save_to: str,
    study_name: str = "",
    rescaling_mode: Union[int, RescalingMode] = RescalingMode.NONE,
    device: str = "cpu",
    merge_strands: bool = False,
):
    """
    Core function for exporting results to a hdf5 file, use it via export_results or export_wg_results

    Parameters
    ----------
    model : pl.LightningModule

    dataset : callable
        {dataset}
    checkpoint : str
        {checkpoint}
    batch_size : int
        {batch_size}
    num_workers : int
        {num_workers}
    save_to : str
        {save_to}
    study_name : str, optional
        {study_name}
    rescaling_mode : int, optional
        {rescaling_mode}
    device : str
        {device}
    merge_strands : bool, optional
        {merge_strands}

    Returns
    -------

    """.format(**PARAM_DESC)
    trained_model = model.load_from_checkpoint(checkpoint, weights_only=False).to(
        device=device
    )

    pred_iter = DataLoader(
        dataset,
        batch_size=batch_size * 4,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    # disable batchnorm + dropout
    trained_model.eval()

    n_regions = len(dataset)
    regions_df = dataset.df.copy()

    index_offset = 0
    data_file = (
        os.path.join(save_to, "predictions.h5")
        if study_name == ""
        else os.path.join(save_to, f"{slugify(study_name)}.predictions.h5")
    )

    counts_lst = [torch.zeros(n_regions) for _ in range(dataset.n_clusters)]

    with h5py.File(data_file, "w") as f:
        # first save regions
        truncation = (dataset.t_x - _Y_LENGTH) // 2
        transformed_regions = regions_df.copy().drop(columns="index")
        transformed_regions[1] += truncation
        transformed_regions[2] -= truncation
        _chr_mapping = {v: k for k, v in enumerate(transformed_regions[0].unique())}
        transformed_regions[0] = transformed_regions[0].map(_chr_mapping)
        dset_rg = f.create_dataset("regions", data=transformed_regions.to_numpy())
        for chr_str, chr_idx in _chr_mapping.items():
            dset_rg.attrs[f"chr_{chr_idx}"] = chr_str

        # then save the predictions
        out_targets = (
            1 if merge_strands and dataset.n_targets > 1 else dataset.n_targets
        )
        ds = f.create_dataset(
            "preds",
            (dataset.n_clusters, n_regions, out_targets, _Y_LENGTH),
            dtype="f",
            chunks=(1, 1, out_targets, _Y_LENGTH),
            compression="gzip",
        )
        ds.attrs["n_clusters"] = dataset.n_clusters
        ds.attrs["n_targets"] = out_targets
        ds.attrs["cluster_names"] = dataset.cluster_names

        for batch_idx, batch in enumerate(pred_iter):
            x, expected_counts, expected_profiles, _, loads, misc = move_data_to_device(
                batch, device=device
            )
            bs = x[0].shape[0]

            with torch.no_grad():
                model_outs = trained_model(x, loads)
            pc_profiles, pc_counts = model_outs[:2]

            cluster_preds = rescaling_prediction(
                pc_profiles,
                pc_counts,
                expected_counts,
                expected_profiles,
                rescaling_mode,
            )

            if cluster_preds.shape[2] > out_targets:
                cluster_preds = cluster_preds.sum(axis=2, keepdims=True)

            ds[:, index_offset : index_offset + bs, :, :] = cluster_preds
            agg_counts = cluster_preds.sum(axis=-1).sum(axis=-1)
            for i, ac in enumerate(agg_counts):
                counts_lst[i][index_offset : index_offset + bs] = torch.from_numpy(ac)
            index_offset += bs

    region_name = (
        regions_df[0]
        .astype(str)
        .str.cat(transformed_regions[1].astype(str), sep=":")
        .str.cat(transformed_regions[2].astype(str), sep="-")
    )

    counts_file = (
        os.path.join(save_to, "counts.csv.gz")
        if study_name == ""
        else os.path.join(save_to, f"{slugify(study_name)}.counts.csv.gz")
    )
    pd.DataFrame(
        {
            dataset.cluster_names[k]: v
            for k, v in enumerate(counts_lst)
            if dataset.cluster_names[k] != __DD_OTHERS_MAGIC
        },
        index=region_name.values,
    ).to_csv(counts_file)


def export_results(
    model: type[pl.LightningModule],
    dataset: str,
    checkpoint: str,
    batch_size: int,
    num_workers: int,
    save_to: str,
    loads_trunc: Optional[int] = None,
    study_name: str = "",
    rescaling_mode: Union[int, RescalingMode] = RescalingMode.NONE,
    pos_only: bool = True,
    device: str = "cpu",
    merge_strands: bool = False,
):
    """
    Exports results to a hdf5 file

    Parameters
    ----------
    model : pl.LightningModule

    dataset : str
        {dataset}
    checkpoint : str
        {checkpoint}
    batch_size : int
        {batch_size}
    num_workers : int
        {num_workers}
    loads_trunc : Optional[int]
        {loads_trunc}
    save_to : str
        {save_to}
    study_name : str, optional
        {study_name}
    rescaling_mode : int, optional
        {rescaling_mode}
    pos_only : bool, optional
        {test_pos_only}
    device : str, optional
        {device}
    merge_strands : bool, optional
        {merge_strands}

    Returns
    -------

    """.format(**PARAM_DESC)
    pred_ds = SequenceSignalDataset(
        root=dataset,
        y_length=_Y_LENGTH,
        is_training=SplitMode.ALL,
        loads_trunc=loads_trunc,
        chromosomal_val=None,
        chromosomal_test=None,
        non_background_only=pos_only,
    )
    _export_results(
        model,
        pred_ds,
        checkpoint,
        batch_size,
        num_workers,
        save_to,
        study_name,
        rescaling_mode,
        device,
        merge_strands,
    )


def export_wg_results(
    model: type[pl.LightningModule],
    checkpoint: str,
    fa_file: str,
    pl_bulk_bw_file: str,
    acc_bw_files: Sequence[str],
    regions_file: str,
    batch_size: int,
    num_workers: int,
    save_to: str,
    mn_bulk_bw_file: Optional[str] = None,
    pl_ct_bw_files: Optional[Sequence[str]] = None,
    mn_ct_bw_files: Optional[Sequence[str]] = None,
    sc_norm_file: Optional[str] = None,
    cluster_names: Optional[Sequence[str]] = None,
    target_sliding_sum: Optional[int] = 0,
    is_training: Union[int, SplitMode] = SplitMode.TRAIN,
    chromosomal_val: Optional[Sequence[str]] = None,
    chromosomal_test: Optional[Sequence[str]] = None,
    loads_trunc: Optional[int] = None,
    study_name: str = "",
    rescaling_mode: Union[int, RescalingMode] = RescalingMode.NONE,
    pos_only: bool = True,
    use_bulk_constraint: Optional[bool] = False,
    merge_strands: bool = False,
    device: str = "cpu",
):
    """
    Exports whole genome results to a hdf5 file

    Parameters
    ----------
    model : pl.LightningModule

    dataset : str
        {dataset}
    checkpoint : str
        {checkpoint}
    batch_size : int
        {batch_size}
    num_workers : int
        {num_workers}
    loads_trunc : Optional[int]
        {loads_trunc}
    save_to : str
        {save_to}
    study_name : str, optional
        {study_name}
    rescaling_mode : int, optional
        {rescaling_mode}
    pos_only : bool, optional
        {test_pos_only}
    use_bulk_constraint : bool, optional
        {use_bulk_constraint}
    merge_strands : bool, optional
        {merge_strands}
    device : str, optional
        {device}

    Returns
    -------

    """.format(**PARAM_DESC)
    pred_ds = DynamicDataset(
        fa_file=fa_file,
        pl_bulk_bw_file=pl_bulk_bw_file,
        acc_bw_files=acc_bw_files,
        regions_file=regions_file,
        mn_bulk_bw_file=mn_bulk_bw_file,
        pl_ct_bw_files=pl_ct_bw_files,
        mn_ct_bw_files=mn_ct_bw_files,
        sc_norm_file=sc_norm_file,
        cluster_names=cluster_names,
        y_length=_Y_LENGTH,
        is_training=is_training,
        loads_trunc=loads_trunc,
        t_x=_WINDOW_SIZE,
        chromosomal_val=chromosomal_val,
        chromosomal_test=chromosomal_test,
        non_background_only=pos_only,
        target_sliding_sum=target_sliding_sum,
        use_bulk_constraint=use_bulk_constraint,
    )
    _export_results(
        model,
        pred_ds,
        checkpoint,
        batch_size,
        num_workers,
        save_to,
        study_name,
        rescaling_mode,
        device,
        merge_strands,
    )


def pred_to_bw(
    pred_file: str,
    save_to: str,
    chrom_size: str,
    min_abs_val: float = 10e-3,
    num_workers: int = 8,
    skip_sort_merge: bool = False,
    binning: Optional[int] = 0,
):
    """
    Convert predictions to signals in BigWig files

    Parameters
    ----------
    pred_file : str

    save_to : str
        {save_to}
    chrom_size : str
        {chrom_size}
    min_abs_val : float
        {min_abs_val}
    num_workers : int
        {num_workers}
    skip_sort_merge : bool
        {skip_sort_merge}
    binning : Optional[int]
        {out_binning}

    Returns
    -------

    """.format(**PARAM_DESC)
    from deepdetails.helper.export import (
        STRAND_COEFF,
        STRAND_LABELS,
        bg_to_bw_core,
        preds_to_bg_star,
    )

    if binning and _Y_LENGTH % binning:
        raise ValueError(f"--out-binning must divide {_Y_LENGTH}; got {binning}")

    with h5py.File(pred_file, "r") as f:
        n_clusters = f["preds"].attrs["n_clusters"]
        n_strands = f["preds"].attrs["n_targets"]
        cluster_names = f["preds"].attrs["cluster_names"]

    pairs = [
        (i, j)
        for i in range(n_clusters)
        for j in range(n_strands)
        if cluster_names[i] != __DD_OTHERS_MAGIC
    ]

    jobs = []
    for ci, si in pairs:
        jobs.append((pred_file, ci, si, save_to, min_abs_val, binning))

    logger.info("Converting predictions to bedGraph files")
    with Pool(num_workers) as p:
        p.starmap(preds_to_bg_star, jobs)

    logger.info("Converting bedGraph files to bigWig files")
    jobs = []
    for idx_cluster in range(n_clusters):
        if cluster_names[idx_cluster] == __DD_OTHERS_MAGIC:
            continue
        safe_cluster_name = slugify(cluster_names[idx_cluster])
        for idx_strand in range(n_strands):
            bg_file = os.path.join(
                save_to, f"C{idx_cluster}.{STRAND_LABELS[idx_strand]}.bg"
            )
            if not os.path.exists(bg_file):
                raise IOError(f"Could not find {bg_file}")
            jobs.append(
                (
                    bg_file,
                    os.path.join(
                        save_to, f"{safe_cluster_name}.{STRAND_LABELS[idx_strand]}"
                    ),
                    chrom_size,
                    STRAND_COEFF[idx_strand],
                    skip_sort_merge,
                )
            )

    with Pool(num_workers) as p:
        p.starmap(bg_to_bw_core, jobs)


def prepare_dataset(
    regions: Sequence[str],
    bulk_pl: str,
    save_to: str,
    chrom_size: str,
    genome_fa: str,
    background_sampling_ratio: float = 0.0,
    fragments: Optional[str] = None,
    barcodes: Optional[str] = None,
    accessibility: Optional[Sequence[str]] = None,
    bulk_mn: Optional[str] = None,
    ref_labels: Optional[Sequence[str]] = None,
    ref_pls: Optional[Sequence[str]] = None,
    ref_mns: Optional[Sequence[str]] = None,
    background_blacklist: Optional[str] = None,
    final_regions: Union[bool, pd.DataFrame] = False,
    merge_overlap_peaks: int = 0,
    keep_frags: bool = False,
    target_sliding_sum: int = 0,
    seed: Optional[int] = None,
    skip_preflight: bool = False,
    accessible_peaks: Optional[str] = None,
    preflight_cutoff: Optional[float] = None,
    nu: float = 0.85,
    candidate_qval: float = 0.01,
    candidate_fc: float = 2,
    max_top_n: int = 1000,
    n_aggs: int = 5,
    min_cells_required: Optional[int] = 20,
    memory_saving: Optional[bool] = False,
    use_qnorm: Optional[bool] = False,
    disable_rpm: Optional[bool] = False,
    collapse_missing_cell_types: Optional[bool] = False,
    combine_cell_types: Optional[Sequence[str]] = None,
    preflight_method: str = "count",
    preflight_min_evidence: float = 3.5,
    preflight_min_fraction: Optional[float] = None,
):
    """Build a dataset for DETAILS

    Parameters
    ----------
    regions : Sequence[str]
        {regions}
    bulk_pl : str
        {bulk_pl}
    save_to : str
        {save_to}
    chrom_size : str
        {chrom_size}
    genome_fa : str
        {genome_fa}
    background_sampling_ratio : float, optional
        {background_sampling_ratio}, by default 0.
    fragments : Optional[str]
        {fragments}
    barcodes : Optional[str]
        {barcodes}
    accessibility : Optional[Sequence[str]]
        {accessibility}
    bulk_mn : Optional[str], optional
        {bulk_mn}, by default None
    ref_labels : Sequence[str]
        {ref_labels}
    ref_pls : Sequence[str]
        {ref_pls}
    ref_mns : Sequence[str]
        {ref_mns}
    background_blacklist : Optional[str]
        {background_blacklist}, by default None
    final_regions : bool, optional
        {final_regions}
    merge_overlap_peaks : int, optional
        {merge_overlap_peaks}
    keep_frags : bool, optional
        {keep_frags}
    target_sliding_sum : Optional[int]
        {target_sliding_sum}
    seed : Optional[int]
        {seed}, by default None
    skip_preflight : Optional[bool]
        {skip_preflight}, by default False
    accessible_peaks : Optional[str]
        {accessible_peaks}
    preflight_cutoff : Optional[float]
        Deprecated alias of preflight_min_fraction.
    candidate_qval : Optional[float]
        {qval_cutoff}    
    candidate_fc : Optional[float]
        {fc_cutoff}
    nu : Optional[float]
        {preflight_nu}
    max_top_n : Optional[int]
        {max_top_n}
    n_aggs : Optional[int]
        {n_aggs}
    min_cells_required : Optional[int]
        {min_cells_required}
    memory_saving : Optional[bool]
        {memory_saving}
    use_qnorm : Optional[bool]
        {use_qnorm}
    disable_rpm : Optional[bool]
        {disable_rpm}
    collapse_missing_cell_types : Optional[bool]
        {collapse_missing_cell_types}
    combine_cell_types : Optional[Sequence[str]]
        {combine_cell_types}
    preflight_method : str
        {preflight_method}
    preflight_min_evidence : float
        {preflight_min_evidence}
    preflight_min_fraction : Optional[float]
        {preflight_min_fraction} None picks the default for preflight_method.
    """.format(**PARAM_DESC)
    if preflight_cutoff is not None:
        if (
            preflight_min_fraction is not None
            and preflight_min_fraction != preflight_cutoff
        ):
            raise ValueError(
                "preflight_cutoff is an alias of preflight_min_fraction; "
                "set only one of them"
            )
        warnings.warn(
            "preflight_cutoff is deprecated, use preflight_min_fraction instead",
            DeprecationWarning,
            stacklevel=2,
        )
        preflight_min_fraction = preflight_cutoff
    norm_factors = None
    if accessibility is None and fragments is None:
        raise ValueError("Either accessibility or fragments must be provided")

    if not final_regions:
        chrom_size_file = genome_fa + ".fai"
        if os.path.exists(chrom_size_file):
            chr_size = pd.read_csv(chrom_size_file, sep="\t", header=None)
            chrs_in_fa = set(chr_size[0].unique())
        else:
            raise IOError(
                f"Expecting chromosome size file {chrom_size_file}."
                f"You can generate it with `samtools faidx`"
            )
        extended_regions = extend_regions_from_mid_points(
            combine_regions(
                list(regions), chrs_in_fa, merge_overlap=merge_overlap_peaks
            ),
            extensions=(_WINDOW_SIZE // 2, _WINDOW_SIZE // 2 - 1),
            chromosome_size=chrom_size,
        )
        extended_regions["region_type"] = 1

        # remove regions on mitochondria or scaffold chromosomes
        extended_regions = (
            extended_regions.loc[
                (extended_regions[0] != "chrM")
                & (~extended_regions[0].str.contains("_"))
            ]
            .copy()
            .reset_index(drop=True)
        )

        # check if all regions are extended successfully, if not, remove failed ones
        d = extended_regions[2] - extended_regions[1]
        if (d == _WINDOW_SIZE).sum() != d.shape[0]:
            n_before = extended_regions.shape[0]
            extended_regions = (
                extended_regions.loc[d == _WINDOW_SIZE].copy().reset_index(drop=True)
            )
            n_after = extended_regions.shape[0]
            logger.warning(
                f"{n_before - n_after} regions removed because of their lengths"
            )

        # sample background regions
        if background_sampling_ratio > 0.0:
            logger.info("Sampling background regions...")
            background_regions = generate_gc_matched_random_regions(
                extended_regions,
                chrom_size,
                genome_fa,
                seed=seed,
                sample_scale_factor=background_sampling_ratio,
                blacklist=background_blacklist,
                dist_compare_plot_file=os.path.join(save_to, "background_sampling.png"),
            )
            background_regions["region_type"] = 0
            logger.info(f"Sampled {background_regions.shape[0]} background regions")

            final_regions = (
                pd.concat(
                    [extended_regions, background_regions[[0, 1, 2, "region_type"]]],
                    ignore_index=True,
                )
                .sort_values(by=[0, 1])  # pyrefly: ignore[bad-argument-type]
                .reset_index(drop=True)
            )
        else:
            final_regions = (
                extended_regions.copy()
                .sort_values(by=[0, 1])  # pyrefly: ignore[bad-argument-type]
                .reset_index(drop=True)
            )
        final_regions = final_regions[[0, 1, 2, "region_type"]]
        final_regions.to_csv(
            os.path.join(save_to, "regions.csv"), header=False, index=False
        )
    else:
        final_regions = pd.read_csv(
            regions if isinstance(regions, str) else regions[0],
            comment="#",
            header=None,
        )

    if fragments is not None:
        if barcodes is None:
            raise ValueError("Either barcodes or fragments must be provided")
        else:
            logger.info(
                "Generating pseudo-bulk accessibility profiles for each cluster in the reference..."
            )
            _ct_frag_dict, _frags_per_ct, ref_labels, _tbc = (
                convert_bulk_frags_to_ct_frags(
                    fragments,
                    barcodes,
                    save_to,
                    reference_labels=ref_labels,
                    memory_saving=memory_saving,
                )
            )
            logger.info("Finished generating pseudo-bulk accessibility profiles.")

            if not skip_preflight:
                if accessible_peaks is not None and os.path.exists(accessible_peaks):
                    if combine_cell_types is not None:
                        to_exclude = [slugify(c) for c in combine_cell_types]
                        collapse_missing_cell_types = True
                    else:
                        logger.info("Preflight check...")
                        accessible_regions = pd.read_csv(
                            accessible_peaks, sep="\t", header=None
                        )
                        to_exclude = preflight_check(
                            _ct_frag_dict,
                            _tbc,
                            accessible_regions,
                            (bulk_pl, bulk_mn if bulk_mn is not None else ""),
                            max_top_n=max_top_n,
                            nu=nu,
                            qval_cutoff=candidate_qval,
                            fc_cutoff=candidate_fc,
                            n_aggs=n_aggs,
                            min_cells_required=min_cells_required
                            if min_cells_required is not None
                            else 20,
                            use_qnorm=use_qnorm if use_qnorm is not None else False,
                            save_to=save_to,
                            preflight_method=preflight_method,
                            preflight_min_evidence=preflight_min_evidence,
                            preflight_min_fraction=preflight_min_fraction,
                            seed=seed,
                        )

                    to_be_collapsed = []
                    for c in to_exclude:
                        if collapse_missing_cell_types:
                            to_be_collapsed.append(
                                (c, _ct_frag_dict[c], _frags_per_ct[c])
                            )
                            logger.info(
                                f"Preflight suggests {c} may not exist in the bulk, collapsing it into {__DD_OTHERS_MAGIC}..."
                            )
                        else:
                            logger.warning(
                                f"Cluster {c} is excluded. If you want to keep it, bypass the preflight check."
                            )
                        del _ct_frag_dict[c]

                    # remove these cell types from the ground truth evaluation set
                    if ref_pls is not None and ref_mns is not None:
                        ref_labels, ref_pls, ref_mns = zip(
                            *[
                                (rl, rp, rm)
                                for rl, rp, rm in zip(ref_labels, ref_pls, ref_mns)
                                if rl not in to_exclude
                            ]
                        )

                        ref_labels, ref_pls, ref_mns = (
                            list(ref_labels),
                            list(ref_pls),
                            list(ref_mns),
                        )
                    else:
                        for c in to_exclude:
                            ref_labels.remove(c)

                    # combining scATAC reference and provide empty refs for the combined one to maintain the pipeline
                    if collapse_missing_cell_types and len(to_be_collapsed) > 0:
                        new_frag_file = f"{save_to}/{__DD_OTHERS_MAGIC}.fragments.tsv"
                        n_merged_frags = merge_fragment_files(
                            [c_config[1] for c_config in to_be_collapsed], new_frag_file
                        )
                        _frags_per_ct[__DD_OTHERS_MAGIC] = n_merged_frags
                        _ct_frag_dict[__DD_OTHERS_MAGIC] = new_frag_file

                        if ref_labels is not None and ref_pls is not None:
                            ref_pls = list(ref_pls)
                            if len(ref_pls) > 0:
                                pl_dest = f"{save_to}/{__DD_OTHERS_MAGIC}.pl.bw"
                                create_empty_bigwig(ref_pls[0], pl_dest)
                                ref_pls.append(pl_dest)
                            if ref_mns is not None and len(ref_mns) > 0:
                                ref_mns = list(ref_mns)
                                mn_dest = f"{save_to}/{__DD_OTHERS_MAGIC}.mn.bw"
                                create_empty_bigwig(ref_mns[0], mn_dest)
                                ref_mns.append(mn_dest)
                        ref_labels.append(__DD_OTHERS_MAGIC)
                else:
                    raise IOError(f"Expecting {accessible_peaks} for preflight check")

            logger.info(
                "Generating pseudo-bulk bigWig files based on their source cell type / cluster..."
            )
            for ct, ctf in _ct_frag_dict.items():
                frag_file_to_bw(
                    ctf,
                    frag_proc="naive",
                    chrom_size=chrom_size,
                    n_frags=_frags_per_ct[ct],
                )
            logger.info(
                "Finished generating pseudo-bulk bigWig files based on their source cell type / cluster..."
            )

            accessibility = []
            norm_factors = []
            for ct in ref_labels:
                accessibility.append(f"{save_to}/{ct}.fragments.bw")
                if not os.path.exists(accessibility[-1]):
                    raise FileNotFoundError(
                        f"Expected generated accessibility BigWig not found: {accessibility[-1]}"
                    )
                norm_factors.append((ct, _frags_per_ct[ct]))
            if not keep_frags:
                for ct in glob(f"{save_to}/*.fragments.tsv"):
                    os.remove(ct)

    # reference
    pl_refs = []
    mn_refs = []
    if ref_labels is not None and ref_pls is not None and ref_mns is not None:
        if len(ref_labels) == len(ref_pls) == len(ref_mns):
            for label, plf, mnf in zip(ref_labels, ref_pls, ref_mns):
                logger.info(f"Adding ground truth for {label}: {plf} {mnf}")
                pl_refs.append(plf)
                mn_refs.append(mnf)

    build_data_volume(
        final_regions,
        [bulk_pl],
        [bulk_mn] if bulk_mn is not None else [],
        accessibility,  # pyrefly: ignore[bad-argument-type]
        _WINDOW_SIZE,
        save_to,
        genome_fa,
        pl_refs,
        mn_refs,
        target_sliding_sum=target_sliding_sum,
    )

    # save RPM-norm factors
    if norm_factors is not None and ref_labels is not None:
        norm_factors = pd.DataFrame(norm_factors)
        norm_factors[1] = (1000.0 * 1000.0) / norm_factors[1]
        pd.DataFrame(norm_factors).to_csv(
            os.path.join(save_to, "scatac.norm.csv"), header=False, index=False
        )

        transformed_norm = norm_factors.copy()
        _mapping = {v: k for k, v in enumerate(norm_factors[0].unique())}
        transformed_norm[0] = transformed_norm[0].map(_mapping)

        with h5py.File(f"{save_to}/data.h5", "a") as fh:
            # write cluster labels
            gr = fh["dec"]
            gr.attrs["cluster_names"] = ",".join(ref_labels)

            # save norm factor
            if transformed_norm is not None:
                if not disable_rpm:
                    ds = fh.create_dataset(
                        "scatac_norm", data=transformed_norm.to_numpy()
                    )
                    for cluster_str, cluster_idx in _mapping.items():
                        ds.attrs[f"c_{cluster_idx}"] = cluster_str
                else:
                    logger.info("RPM normalization disabled.")
            else:
                logger.info("Normalization factors not calculated.")


def merge_rep_preds(
    in_pred_files: Sequence[str],
    save_to: str,
    keep_old: bool = False,
    quiet: bool = False,
):
    """
    Merge predictions from multiple replicate runs
    
    Parameters
    ----------
    in_pred_files : Sequence[str]
        {preds}
    save_to : str
        {save_to}
    keep_old : bool
        {keep_old_preds}
    quiet : bool
        {quiet}

    Returns
    -------

    Raises
    ------
    ValueError
        If fewer than two input files are provided, or if the input files
        disagree on regions, prediction shapes, or attributes.

    """.format(**PARAM_DESC)
    if len(in_pred_files) < 2:
        raise ValueError(
            "Need at least two prediction files to merge replicates, "
            f"got {len(in_pred_files)}: {list(in_pred_files)}"
        )

    logger.info(f"Merging (averaging) {in_pred_files} into {save_to}")

    with ExitStack() as stack:
        ins = [stack.enter_context(h5py.File(f, "r")) for f in in_pred_files]

        # check regions
        regions = [i["regions"][:] for i in ins]
        if not all(np.array_equal(r, regions[0]) for r in regions[1:]):
            raise ValueError(
                "Expecting regions to be consistent across all input files, "
                f"but they differ among {list(in_pred_files)}"
            )

        region_attrs = [dict(i["regions"].attrs.items()) for i in ins]
        if not compare_dicts(region_attrs):
            raise ValueError(
                "Expecting region attributes to be consistent across all input "
                f"files, got {region_attrs}"
            )

        # check pred shapes
        pred_shapes = [i["preds"].shape for i in ins]
        if not all(s == pred_shapes[0] for s in pred_shapes[1:]):
            raise ValueError(
                "Expecting predictions to be the same shape across all input "
                f"files, got {pred_shapes}"
            )

        # check pred attrs
        pred_attrs = [dict(i["preds"].attrs.items()) for i in ins]
        if not compare_dicts(pred_attrs):
            raise ValueError(
                "Expecting predictions to have the same set of attributions "
                f"across all input files, got {pred_attrs}"
            )

        out = stack.enter_context(h5py.File(save_to, "w"))

        # copy region definitions
        dset_rg = out.create_dataset("regions", data=regions[0])
        for attr_name, attr_value in ins[0]["regions"].attrs.items():
            dset_rg.attrs[attr_name] = attr_value

        # create dataset for the predictions
        ds = out.create_dataset(
            "preds",
            pred_shapes[0],
            dtype="f",
            chunks=(1, 1, pred_shapes[0][2], pred_shapes[0][3]),
            compression="gzip",
        )
        ds.attrs["n_clusters"] = ins[0]["preds"].attrs["n_clusters"]
        ds.attrs["n_targets"] = ins[0]["preds"].attrs["n_targets"]
        ds.attrs["cluster_names"] = ins[0]["preds"].attrs["cluster_names"]

        # calculate the average
        for idx in tqdm(range(pred_shapes[0][1]), disable=quiet):
            per_rep_values = np.stack([i["preds"][:, idx, :, :] for i in ins])
            ds[:, idx, :, :] = per_rep_values.mean(axis=0)

    logger.info("Merging completed")

    if not keep_old:
        logger.info("Removing predictions from replicate runs")
        for f in in_pred_files:
            os.remove(f)


def export_attr(
    checkpoint: str,
    dataset: str,
    save_to: str,
    batch_size: int,
    device: str = "cuda",
    chrom_size: Optional[str] = None,
    hide_progress_bar: bool = False,
):
    """
    Export attribution from the model

    Parameters
    ----------
    checkpoint : str
        {checkpoint}
    dataset : str
        {dataset}
    save_to : str
        {save_to}
    batch_size : int
        {batch_size}
    device : str
        {device}
    chrom_size : Optional[str]
        {chrom_size}
    hide_progress_bar : bool
        Verbose or quiet

    Returns
    -------

    """.format(**PARAM_DESC)
    model = DeepDETAILS.load_from_checkpoint(checkpoint, weights_only=False)
    summarized_model = ModelWithSummarization(model, summarizer="sum").to(device=device)

    raw_ds = SequenceSignalDataset(
        root=dataset,
        y_length=_Y_LENGTH,
        is_training=SplitMode.TRAIN,
        non_background_only=True,
        chromosomal_val=None,
        chromosomal_test=None,
    )
    reduced_ds = ReducedDataset(raw_ds)

    attr_h5 = ixg(
        summarized_model,
        reduced_ds,
        batch_size=batch_size,
        save_to=save_to,
        quiet=hide_progress_bar,
    )

    def validate_aux_opt(x):
        if x is not None:
            if os.path.exists(x) and os.path.isfile(x):
                return True
        return False

    if validate_aux_opt(reduced_ds.region_file) and validate_aux_opt(chrom_size):
        for idx in range(raw_ds.n_clusters):
            write_scores_to_bigwigs(
                attr_h5,
                reduced_ds.region_file,
                idx,
                os.path.join(save_to, f"C{idx}.bw"),
                chrom_size,  # pyrefly: ignore[bad-argument-type]
            )
    else:
        logger.info(
            "Skip exporting attribution bigwigs since regions and chrom_size are not available."
        )
