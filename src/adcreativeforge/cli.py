"""Thin command line entry point for reproducible local runs."""
import argparse


def main(argv=None):
    cli = argparse.ArgumentParser(prog="acf")
    commands = cli.add_subparsers(dest="command", required=True)

    build = commands.add_parser("prepare", help="Build an attributed, split-disjoint ABO subset")
    build.add_argument("--output", required=True)
    build.add_argument("--cache", required=True)
    for name, default in [("train", 36), ("val", 8), ("test", 12), ("seed", 173)]:
        build.add_argument("--" + name, type=int, default=default)

    fit = commands.add_parser("train", help="Train or resume Stable Diffusion UNet LoRA on CUDA")
    fit.add_argument("--config", required=True)
    fit.add_argument("--manifest", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--model-path")
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--until", type=int)

    generate = commands.add_parser("benchmark", help="Generate matched diffusion ablations")
    generate.add_argument("--manifest", required=True)
    generate.add_argument("--config", required=True)
    generate.add_argument("--output", required=True)
    generate.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    generate.add_argument("--adapter")
    generate.add_argument("--ip-model")
    generate.add_argument("--ip-revision")
    generate.add_argument("--split", choices=["val", "test"], default="test")
    generate.add_argument("--arms", nargs="+")
    generate.add_argument("--max-products", type=int)

    score = commands.add_parser("evaluate", help="Score and rank generated images")
    score.add_argument("--manifest", required=True)
    score.add_argument("--candidates", required=True)
    score.add_argument("--config", required=True)
    score.add_argument("--output", required=True)
    score.add_argument("--clip", required=True)
    score.add_argument("--dino", required=True)
    score.add_argument("--vlm")
    score.add_argument("--no-ocr", action="store_true")

    optimize = commands.add_parser("optimize", help="Refine a SKU with a fixed candidate budget")
    for arg in ("manifest", "config", "output", "model", "ip-model", "clip", "dino", "product-id"):
        optimize.add_argument("--" + arg, required=True)
    optimize.add_argument("--adapter")
    optimize.add_argument("--budget", type=int, default=4)
    optimize.add_argument("--seed", type=int, default=911)

    copy = commands.add_parser("copy", help="Benchmark bilingual Qwen copy generation")
    copy.add_argument("--manifest", required=True)
    copy.add_argument("--output", required=True)
    copy.add_argument("--model", required=True)
    copy.add_argument("--revision")
    copy.add_argument("--adapter")
    copy.add_argument("--max-products", type=int)

    copy_one = commands.add_parser("copy-one", help="Generate local Qwen copy for a product brief")
    for arg in ("model", "category", "color", "market", "audience", "style"):
        copy_one.add_argument("--" + arg, required=True)
    copy_one.add_argument("--language", required=True, choices=["en", "zh"])
    copy_one.add_argument("--revision")
    copy_one.add_argument("--adapter")

    human = commands.add_parser("human", help="Create or score a blinded human review")
    human.add_argument("--manifest", required=True)
    human.add_argument("--scores", required=True)
    human.add_argument("--output", required=True)
    human.add_argument("--ratings")
    human.add_argument("--candidates-root")
    human.add_argument("--products", type=int, default=6)
    human.add_argument("--seed", type=int, default=3169)

    video = commands.add_parser("video", help="Run a genuine image-conditioned video diffusion model")
    video.add_argument("--source", required=True)
    video.add_argument("--output", required=True)
    video.add_argument("--model", required=True)
    video.add_argument("--revision")
    video.add_argument("--dino")
    video.add_argument("--seed", type=int, default=503)

    demo = commands.add_parser("demo", help="Browse local experiment results with Gradio")
    demo.add_argument("--benchmark", required=True)
    demo.add_argument("--metrics", required=True)
    demo.add_argument("--manifest", required=True)
    demo.add_argument("--copy")
    demo.add_argument("--research", help="v0.3 evidence directory for the optional retrieval and video tabs")
    args = cli.parse_args(argv)
    if args.command == "prepare":
        from .data import prepare
        print(f"Prepared {len(prepare(args.output, args.cache, args.train, args.val, args.test, args.seed))} products")
    elif args.command == "train":
        from .training import train
        print(train(args.config, args.manifest, args.output, args.model_path, args.resume, args.until))
    elif args.command == "benchmark":
        from .visual import benchmark
        print(benchmark(args.manifest, args.config, args.output, args.model, args.adapter,
                        args.ip_model, args.ip_revision, args.split, args.arms, args.max_products))
    elif args.command == "evaluate":
        from .metrics import evaluate
        print(evaluate(args.manifest, args.candidates, args.output, args.config, args.clip,
                       args.dino, not args.no_ocr, args.vlm))
    elif args.command == "optimize":
        from .visual import optimize
        print(optimize(args.manifest, args.config, args.output, args.model, args.adapter, args.ip_model,
                       args.clip, args.dino, args.product_id, args.budget, args.seed))
    elif args.command == "copy":
        from .copygen import benchmark_copy
        print(benchmark_copy(args.manifest, args.output, args.model, args.revision, args.adapter, args.max_products))
    elif args.command == "copy-one":
        import json
        from .copygen import CopyModel, prompt_for, screen

        facts = {"category": args.category, "color": args.color}
        messages = prompt_for(facts, args.language, args.market, args.audience, args.style)
        text = CopyModel(args.model, args.revision, args.adapter).generate(messages)
        print(json.dumps({"copy": text, "screen": screen(text, facts, args.language)}, ensure_ascii=False))
    elif args.command == "human":
        from .review import prepare_review, score_review
        if args.ratings:
            print(score_review(args.output, args.scores, args.ratings))
        else:
            print(prepare_review(args.manifest, args.scores, args.output, args.products, args.seed, args.candidates_root))
    elif args.command == "video":
        from .video import image_to_video
        print(image_to_video(args.source, args.output, args.model, args.revision, args.dino, args.seed))
    elif args.command == "demo":
        from .demo import launch
        launch(args.benchmark, args.metrics, args.manifest, args.copy, args.research)


if __name__ == "__main__":
    main()
