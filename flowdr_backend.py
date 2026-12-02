"""Train and reload the separately installed FlowDR backend."""

from argparse import Namespace
import importlib.util
from pathlib import Path
from statistics import mean, stdev


def add_arguments(parser):
    parser.add_argument("--core", type=Path, required=True, help="Path to the local Flow-DR package.")
    parser.add_argument("--dataset", choices=("Gdataset", "Cdataset", "lrssl"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-root", type=Path, help="Defaults to the core package's data directory.")


def load_private_core(core_dir, data_root):
    entrypoint = core_dir.resolve() / "flowdr.py"
    if not entrypoint.is_file():
        raise ValueError("--core must point to a local Flow-DR package containing flowdr.py.")
    spec = importlib.util.spec_from_file_location("_flowdr_private", entrypoint)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    data_root = (data_root or (entrypoint.parent / "data")).resolve()
    core.verify_files(data_root)
    backend, _ = core.load_backend(data_root)
    return core, backend, data_root


def run(command):
    core, backend, data_root = load_private_core(command.core, command.data_root)
    _train(command, core, backend, data_root)
    _test(command, core, backend)


def _train(command, core, backend, data_root):
    import torch

    config = core.read(core.ROOT / "configs" / f"{command.dataset}.json")
    if not (config["test_select_best"] and config["test_select_interval"] == 1
            and config["test_select_metric"] == "auroc"):
        raise ValueError("This adapter expects the archived FlowDR checkpoint selection settings.")
    original_train_fold = backend.train_fold
    original_evaluate = backend.evaluate
    model_hash = core.sha(backend.__file__)

    def train_fold(args, dataset, graph, truth, fold):
        epoch, selected_epoch = 0, 0
        best_auc, state = -1.0, None

        def capture(args, model, *inputs):
            nonlocal epoch, selected_epoch, best_auc, state
            auroc, ap = original_evaluate(args, model, *inputs)
            epoch += 1
            if auroc > best_auc:
                selected_epoch = epoch
                best_auc = auroc
                state = {name: value.detach().cpu().clone()
                         for name, value in model.state_dict().items()}
            return auroc, ap

        backend.evaluate = capture
        try:
            row = original_train_fold(args, dataset, graph, truth, fold)
        finally:
            backend.evaluate = original_evaluate
        if (state is None or selected_epoch != row["selected_epoch"]
                or best_auc != row["auroc"] or epoch != args.epochs):
            raise RuntimeError(f"Could not reproduce the private backend's selection for fold {fold}.")
        run = Path(args.results_root) / args.data_name
        folder = run / "checkpoints"
        folder.mkdir(exist_ok=True)
        path = folder / f"fold_{fold:02d}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({"state_dict": state, "dataset": args.data_name, "fold": fold,
                    "selected_epoch": selected_epoch, "model_sha256": model_hash,
                    "config_sha256": core.sha(run / "effective_config.json")}, temporary)
        temporary.replace(path)
        return row

    backend.train_fold = train_fold
    try:
        core.train_one(command.dataset, data_root, command.output, command.device, command.smoke)
    finally:
        backend.train_fold = original_train_fold


def _test(command, core, backend):
    import torch

    run = command.output.resolve() / command.dataset
    status = core.read(run / "run_status.json")
    if status["status"] != "complete":
        raise ValueError("Select a completed FlowDR training run.")
    config_path = run / "effective_config.json"
    config = core.read(config_path)
    if config["data_name"] != command.dataset or config["split_mode"] != "edge10":
        raise ValueError("The run configuration does not match the requested dataset and split mode.")
    args = Namespace(**config)
    args.device = backend.resolve_device(command.device)
    backend.setup_seed(args.seed)
    data = backend.DrugDataLoader(command.dataset, args.device, symm=True, k=args.num_neighbor,
                                  weighted_feat_graph=args.weighted_fgcn_graph,
                                  exclude_self_feat_knn=args.exclude_self_feat_knn)
    args = backend.prepare_args(args, data)
    truth = backend.load_ground_truth(command.dataset)
    config_hash = core.sha(config_path)
    model_hash = core.sha(backend.__file__)
    print(f"Re-evaluating {command.dataset} ({'smoke run' if status['smoke_test'] else 'ten-fold run'})")
    rows = []
    for fold in range(1, args.folds + 1):
        path = run / "checkpoints" / f"fold_{fold:02d}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = (command.dataset, fold, model_hash, config_hash)
        actual = (checkpoint["dataset"], checkpoint["fold"],
                  checkpoint["model_sha256"], checkpoint["config_sha256"])
        if actual != expected:
            raise ValueError(f"Checkpoint provenance does not match {path}.")
        graph = data.data_cv[fold - 1]
        encoder = graph["train"][0].int().to(args.device)
        if args.positive_encoder_only:
            encoder = backend.positive_relation_encoder_graph(encoder)
        drug_features = torch.as_tensor(data.drug_sim_features, dtype=torch.float32, device=args.device)
        disease_features = torch.as_tensor(data.disease_sim_features, dtype=torch.float32, device=args.device)
        fixed = (encoder, graph["train"][1].int().to(args.device), data.drug_graph.to(args.device),
                 drug_features, data.drug_feature.to(args.device), data.disease_graph.to(args.device),
                 disease_features, data.disease_feature.to(args.device))
        matrix, _ = backend.build_train_matrix(graph, truth, args.device)
        drug_operator = backend.topk_graph_operator(drug_features, args.graph_topk)
        disease_operator = backend.topk_graph_operator(disease_features, args.graph_topk)
        model = backend.AdaDRGSFM(args).to(args.device)
        model.load_state_dict(checkpoint["state_dict"])
        auroc, ap = backend.evaluate(args, model, graph, fixed, matrix, drug_operator,
                                     disease_operator, truth)
        rows.append((auroc, ap))
        print(f"Fold {fold:02d}  AUROC {auroc:.6f}  AUPR (AP) {ap:.6f}")
    if len(rows) > 1:
        aurocs, aps = zip(*rows)
        print(f"Mean +/- SD  AUROC {mean(aurocs):.6f} +/- {stdev(aurocs):.6f}  "
              f"AUPR (AP) {mean(aps):.6f} +/- {stdev(aps):.6f}")
