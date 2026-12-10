"""Sample original vacancy generators on CPU; optionally evaluate one N24 SEARCH request."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from cathode_cvae.learning.generate_mask import resolve_request
from cathode_cvae.learning.models import make_model, validate_context_spec
from cathode_cvae.learning.explicit_layer_condition import request_power

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_generator(checkpoint, cfg):
    """Build the recorded architecture and load its tensor-only state strictly on CPU."""
    model = make_model(
        cfg["kind"], n_sites=cfg["n_sites"], condition_dim=cfg["condition_dim"],
        latent_dim=cfg["latent_dim"], hidden_dim=cfg["hidden_dim"],
        encoder_kind=cfg.get("encoder_kind","dense"), graph_data=cfg.get("graph"),
        graph_context=cfg.get("graph_context",False), context_spec=cfg.get("decoder_context_spec"),
        remaining_count_features=cfg.get("remaining_count_features",False),
        encoder_physical_spec=cfg.get("encoder_physical_spec"), local_decoder=cfg.get("local_decoder",False),
        coarse_layer_decoder=cfg.get("coarse_layer_decoder",False), soap_spec=cfg.get("soap_spec"),
        conditional_prior=cfg.get("conditional_prior",False))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    if cfg.get("graph_context") and cfg.get("decoder_context_spec") is not None:
        validate_context_spec(cfg["decoder_context_spec"], model.graph_context.to_spec())
    return model.eval()


def sample_n24(args, cfg, checkpoint, parent, library, reference_dir):
    """Use the paper's midpoint, normal draws and per-site sampling uniforms."""
    req = read(reference_dir / "requests.json")[args.window]
    ctrl = read(reference_dir / "layer_order_reference.json")
    target = request_power(ctrl, args.window, args.order) if args.order else None
    if args.method == "Denoiser":
        from cathode_cvae.graph import build_periodic_graph
        from cathode_cvae.parent_spec import ParentSpec
        den = load_source(library / "source_project/denoising_scripts/denoiser.py", "denoiser")
        with np.load(parent, allow_pickle=False) as f:
            crystal = ParentSpec.from_legacy(dict(f), source_sha256=digest(parent))
        model = den.Denoiser(build_periodic_graph(crystal, cutoff_A=5.0))
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["state_dict"])
        from cathode_cvae.continuous_energy import encode
        c = encode(read(reference_dir / "continuous_reference.json"), 12, req["target_eV_atom"],
                   mode="continuous_percentile")
        order, u = den.proposal_streams(args.seed, args.window, 512)
        return den.sample(model.eval(), torch.as_tensor(c).repeat(args.draws,1),
                          torch.as_tensor(order[:args.draws]), [torch.from_numpy(x[:args.draws]) for x in u])
    model = load_generator(checkpoint, cfg)
    if cfg["condition_mode"]=="multibin":
        c = resolve_request(cfg,12,requested_bin=req["coarse_bin"])[0]
    else:
        c = resolve_request(cfg,12,energy_target_eV_atom=req["target_eV_atom"],
                            physical_target=target if args.method=="explicit_ar" else None)[0]
    def rng(purpose):
        return np.random.default_rng(np.random.SeedSequence([20261116,args.seed,args.window,purpose]))
    u = rng(0).random((512,24),dtype=np.float32)[:args.draws]
    normal = rng(1).standard_normal((512,2)).astype(np.float32)[:args.draws]
    z = normal if model.has_latent else np.empty((args.draws,0),np.float32)
    if args.calibrated or (args.order and args.method == "SOAP_CVAE"):
        option = checkpoint.with_name("calibration.json")
        rel = option.relative_to(args.weights).as_posix()
        cal = read(checked(option,read(HERE / "calibration_sha256.json")[rel]))
        direction = np.asarray(cal["direction"])
        t = next((r["projected_latent"] for r in cal["targets"] if
                  r["index"] == args.window and r["quantile"] == args.order),None)
        if args.calibrated:
            sampler = load_source(library / "scripts/calibrated_joint.py","calibrated_joint")
            z = sampler.conditioned_draws(normal,np.asarray(cal["window_mean"][args.window]),
                                          np.asarray(cal["window_cholesky"][args.window]),direction,t)
        elif t is not None:
            d = direction.astype(np.float32)
            z = normal+(np.float32(t) - normal@d)[:,None]*d
    kwargs = {}
    if cfg.get("coarse_layer_decoder"):
        from cathode_cvae.learning.coarse_layer_model import LAYER_COUNT
        # Match the hierarchy's independent per-layer stream used in the reported comparison.
        kwargs["coarse_uniforms"] = torch.from_numpy(rng(9).random((512,LAYER_COUNT),dtype=np.float32)[:args.draws])
    masks = model.sample(torch.as_tensor(c).repeat(args.draws,1),12,z=torch.from_numpy(z),
                         uniforms=torch.from_numpy(u),**kwargs)
    return masks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parent / "final_project")
    parser.add_argument("--weights",type=Path,default=HERE,help="directory where the ZIP was extracted")
    parser.add_argument("--reference",choices=("mixed","uma","mace","uma_static"),default="mixed")
    parser.add_argument("--method",default="CVAE_D2_continuous_percentile")
    parser.add_argument("--seed",type=int,default=2026111601,help="trained fit seed and proposal stream")
    parser.add_argument("--draws",type=int,choices=range(1,513),metavar="1..512",default=8)
    parser.add_argument("--window",type=int,choices=range(9),default=4,help="N24 TRAIN energy window (0–8)")
    parser.add_argument("--order",choices=("q25","q75"),help="joint order request for explicit_ar or SOAP_CVAE")
    parser.add_argument("--calibrated",action="store_true",help="use the frozen per-window Gaussian with SOAP_CVAE")
    parser.add_argument("--n48-count",type=int,choices=(12,24,36),default=24)
    parser.add_argument("--n48-bin",choices=("low","middle","high"),default="middle")
    parser.add_argument("--verify-example",action="store_true",help="compare to the archived eight-mask fixture for this request")
    parser.add_argument("--output",type=Path,help="write occupancy masks as uint8 .npy")
    args=parser.parse_args()
    if (args.order and args.method not in {"SOAP_CVAE","explicit_ar"}) or (args.method=="explicit_ar" and not args.order):
        parser.error("--order applies to SOAP_CVAE or explicit_ar and is required for explicit_ar")
    if args.calibrated and args.method!="SOAP_CVAE":
        parser.error("--calibrated requires SOAP_CVAE")
    if args.draws > 8:
        from cathode_cvae.runtime import require_compute_allocation
        require_compute_allocation()
    args.weights=args.weights.resolve()
    with (HERE / "manifest.csv").open() as f:
        fits=[r for r in csv.DictReader(f) if r["reference"]==args.reference and r["method"]==args.method
              and int(r["fit_seed"])==args.seed]
    if len(fits)!=1:
        parser.error("Fit not found. Select a reference, method and seed from manifest.csv")
    row=fits[0]
    checkpoint=checked(args.weights / row["exported_file"],row["exported_sha256"])
    cfg=read(checked(checkpoint.with_name("configuration.json"),row["config_sha256"]))
    torch.set_num_threads(1)
    project=args.project.resolve()
    data=project / "artifacts/final_paper_20261212/data"
    n=int(row["cell"])
    parent=checked(data / "parent.npz" if n==24 else project / "artifacts/n48_training/parent.npz",row["parent_sha256"])
    result=dict(reference=args.reference,method=args.method,fit_seed=args.seed)
    with torch.inference_mode():
        if n==24:
            ref=data/args.reference
            x=sample_n24(args,cfg,checkpoint,parent,project/"scripts/final_paper_20261212/archive",ref)
            masks=x.cpu().numpy().astype("uint8")
            scorer=load_source(project/"scripts/final_paper_20261212/score_masks.py","score_masks")
            result.update(scorer.score(masks,args.reference,args.window,args.order))
            count=12
        else:
            model=load_generator(checkpoint,cfg)
            c=resolve_request(cfg,args.n48_count,requested_bin=args.n48_bin)[0]
            rng=torch.Generator(device="cpu").manual_seed(args.seed)
            x=model.sample(torch.as_tensor(c).repeat(args.draws,1),args.n48_count,generator=rng)
            masks=x.cpu().numpy().astype("uint8")
            count=args.n48_count
    if masks.shape!=(args.draws,n) or not np.isin(masks,(0,1)).all() or not (masks.sum(1)==count).all():
        raise RuntimeError("Generated mask failed the composition or shape check")
    if args.output:
        np.save(args.output,masks,allow_pickle=False)
    result.update(sites=n,occupied=count,shape=list(masks.shape),occupancy_sha256=hashlib.sha256(masks.tobytes()).hexdigest())
    if args.verify_example:
        examples=read(HERE / "cpu_examples.json")
        match=next((r for r in examples if r["reference"]==args.reference and r["method"]==args.method
                    and r["fit_seed"]==args.seed and r["shape"]==result["shape"] and n==24
                    and r.get("window")==args.window and r.get("order")==args.order
                    and r.get("calibrated")==args.calibrated),None)
        if match is None:
            parser.error("No archived example for these arguments; see cpu_examples.json")
        if result["occupancy_sha256"]!=match["archived_GPU_occupancy_sha256"]:
            raise RuntimeError("Generated masks differ from the archived eight-mask reference")
        result["archived_GPU_mask_replay"]="matched"
    print(json.dumps(result, indent=2))


if __name__=="__main__":
    main()
