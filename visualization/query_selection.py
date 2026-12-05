"""Resolve question text to positions in the model input."""
import re


def resolve_queries(tokenizer, input_ids, question, specs, image_token_id):
    if not specs:
        raise ValueError("QUERIES cannot be empty")
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        raise ValueError("Query names must be unique ASCII letters/digits/underscores/hyphens")
    text = tokenizer.decode(input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != input_ids:
        raise ValueError("Tokenizer decode/encode did not preserve the actual input IDs; refusing approximate alignment")
    starts = [m.start() for m in re.finditer(re.escape(question), text)]
    if len(starts) != 1:
        raise ValueError(f"Full question must occur once in the prompt; found {len(starts)}")
    groups = []
    for spec in specs:
        if spec.get("type") == "last_prompt":
            positions = [len(input_ids) - 1]
        elif "position" in spec:
            positions = [int(spec["position"])]
        else:
            term = spec.get("text", "")
            if not term:
                raise ValueError(f"Empty text for query {spec['name']}")
            pattern = (r"(?<!\w)" if term[0].isalnum() else "") + re.escape(term)
            pattern += r"(?!\w)" if term[-1].isalnum() else ""
            matches = list(re.finditer(pattern, question))
            if "occurrence" not in spec and len(matches) != 1:
                raise ValueError(f"{term!r}: found {len(matches)} matches; set a one-based occurrence")
            occurrence = spec.get("occurrence", 1)
            if not isinstance(occurrence, int) or not 1 <= occurrence <= len(matches):
                raise ValueError(f"{term!r}: occurrence {occurrence} is unavailable ({len(matches)} matches)")
            match = matches[occurrence - 1]
            left, right = starts[0] + match.start(), starts[0] + match.end()
            positions = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if b > left and a < right and b > a]
            covered = sorted((max(left, a), min(right, b)) for i, (a, b) in enumerate(encoded["offset_mapping"]) if i in positions)
            end = left
            for a, b in covered:
                if a > end and text[end:a].strip():
                    raise ValueError(f"Uncovered characters in query {spec['name']}")
                end = max(end, b)
            if not positions or end < right:
                raise ValueError(f"Incomplete token alignment for {spec['name']}")
        if any(p < 0 or p >= len(input_ids) or input_ids[p] == image_token_id for p in positions):
            raise ValueError(f"Query {spec['name']} must select valid non-image token positions")
        groups.append(dict(name=spec["name"], specification=spec, positions=positions,
            tokens=[dict(position=p, token_id=input_ids[p], decoded=tokenizer.decode([input_ids[p]])) for p in positions]))
    positions = sorted({p for group in groups for p in group["positions"]})
    return groups, positions
