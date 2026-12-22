"""Write tables T2-T5, the hypothesis table and figures F2-F9 from ``dissect_outputs``."""

import argparse
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", default="dissect_outputs")
    parser.add_argument("--semcg-alignment", help="semantic_granularity_all.csv of a SemCG run on ACDC (for H5)")
    parser.add_argument("--images", action="store_true", help="Also draw F2 (concept bank) and F3 (unit gallery), which need MRI data and checkpoints.")
    args = parser.parse_args()
    from dissect.reporting import write_report

    print(write_report(args.root, args.semcg_alignment).to_string())
    if args.images:
        from dissect.gallery import write_galleries

        write_galleries(args.root)


if __name__ == "__main__":
    main()
