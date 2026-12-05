import argparse
import json
from pathlib import Path
from fovis.inference import add_model_arguments, load_model, predict, question_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Use a new output path: {output}")
    records = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit is not None:
        records = records[:args.limit]
    if not records:
        raise ValueError("The evaluation manifest is empty")
    for row in records:
        if len(row.get("images", [])) != 1 or not Path(row["images"][0]).is_file():
            raise ValueError("Each record must contain one existing image path in 'images'")
    output.parent.mkdir(parents=True, exist_ok=True)
    model, processor, finish = load_model(args)
    with output.open("x", encoding="utf-8") as file:
        for row in records:
            multi = row.get("multi_select", row.get("category") == "Land use classification/Overall Land use classification")
            prompt = question_prompt(row["question"], row.get("options"), multi)
            result = predict(model, processor, row["images"][0], prompt, args.max_new_tokens)
            if finish is not None:
                finish()
                finish = None
            result.update(index=row.get("index"), question=row["question"], reference_answer=row.get("answer"))
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()
            print(json.dumps({"index": result["index"], "answer": result["answer"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
