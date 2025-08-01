import argparse
import os
from src.prompt import build_prompt

def main():
    parser = argparse.ArgumentParser(description="OptiPattern. Generator of prompts.")

    parser.add_argument(
        "--example-graph",
        type=str,
        required=False,
        help="Path example graph file",
        default=""
    )
    parser.add_argument(
        "--high-quality-solution-example",
        type=str,
        required=False,
        help="Path of high-quality-solution for example graph",
        default=""
    )
    parser.add_argument(
        "--evaluation-graph",
        type=str,
        required=True,
        help="Path evaluation graph file OR folder containing multiple graph files"
    )

    args = parser.parse_args()

    if args.example_graph and not args.high_quality_solution_example:
        parser.error("--high-quality-solution-example is required because --example-graph exists.")

    # Si es una carpeta, procesar todos los archivos
    if os.path.isdir(args.evaluation_graph):
        for filename in os.listdir(args.evaluation_graph):
            path = os.path.join(args.evaluation_graph, filename)
            if os.path.isfile(path):
                build_prompt(path, args.example_graph, args.high_quality_solution_example)
    else:
        # Es un solo archivo
        build_prompt(args.evaluation_graph, args.example_graph, args.high_quality_solution_example)


if __name__ == "__main__":
    main()
