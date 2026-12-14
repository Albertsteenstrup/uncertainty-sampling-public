from dataclasses import dataclass
import math
from os.path import commonprefix


@dataclass
class ResponseTokens:
    ids: list[int]
    reasoning_count: int
    offsets: list[tuple[int, int]]
    provenance: dict


def decode_tokens(tokenizer, ids):
    return tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def encode_tokens(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return ids


def terminal_stream_buffer(entry, tokenizer, prompt, ids, text, decoded, *, omitted_stop=False):
    valid_end = (
        (entry.get("truncated") is True and entry.get("finish_reason") == "length" and not omitted_stop)
        or (entry.get("truncated") is False and entry.get("finish_reason") == "stop" and omitted_stop)
    )
    if not valid_end or not decoded.startswith(text) or not decoded.endswith("\ufffd"):
        raise ValueError("Generation token IDs do not decode to model_response")
    from tokenizers import __version__ as decoder_version
    from tokenizers.decoders import DecodeStream

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("Generation token IDs do not decode to model_response")
    stream = DecodeStream(ids=prompt, skip_special_tokens=False)
    pieces, last_emitted = [], -1
    for position, token in enumerate(ids):
        piece = stream.step(backend, token)
        if piece:
            pieces.append(piece)
            last_emitted = position
    if "".join(pieces) != text or last_emitted == len(ids) - 1:
        raise ValueError("Generation token IDs do not decode to model_response")
    return {"decoder": "tokenizers.DecodeStream", "decoder_version": decoder_version,
            "prompt_prefill": True, "skip_special_tokens": False,
            "token_positions": list(range(last_emitted + 1, len(ids))),
            "batch_decode_suffix": decoded[len(text):]}


def response_tokens(entry, tokenizer, reconstructed_prompt_ids, *, model_eos_token_ids=None) -> ResponseTokens:
    reasoning = entry.get("reasoning_trace", "")
    answer = entry.get("final_answer", "")
    text = entry.get("model_response", reasoning + answer)
    if reasoning + answer != text:
        raise ValueError("Split text does not reconstruct model_response")
    saved = entry.get("output_token_ids")
    prompt = entry.get("prompt_token_ids")
    if saved is not None or prompt is not None:
        if not isinstance(saved, list) or not isinstance(prompt, list):
            raise ValueError("Exact token replay needs both prompt and output IDs")
        if not all(type(i) is int and i >= 0 for i in saved + prompt):
            raise ValueError("Malformed generation token IDs")
        if prompt != reconstructed_prompt_ids:
            raise ValueError("Saved generation prompt IDs differ from scoring prompt")
        ids = list(saved)
        mode = "generation_ids"
    else:
        ids = encode_tokens(tokenizer, text)
        mode = "joint_text_legacy"
    omitted_stop = False
    stop_ids = set(getattr(tokenizer, "all_special_ids", []))
    stop_ids.add(getattr(tokenizer, "eos_token_id", None))
    if model_eos_token_ids is not None:
        declared = [model_eos_token_ids] if type(model_eos_token_ids) is int else model_eos_token_ids
        if not isinstance(declared, list) or any(type(i) is not int or i < 0 for i in declared):
            raise ValueError("Malformed model EOS token IDs")
        if entry.get("finish_reason") == "stop" and entry.get("truncated") is False:
            stop_ids.update(declared)
    if ids and ids[-1] in stop_ids:
        without_stop = decode_tokens(tokenizer, ids[:-1])
        if without_stop == text:
            ids.pop()
            omitted_stop = True
        elif entry.get("truncated") is False and entry.get("finish_reason") == "stop":
            try:
                terminal_stream_buffer(
                    entry, tokenizer, prompt, ids[:-1], text, without_stop, omitted_stop=True
                )
            except ValueError:
                pass
            else:
                ids.pop()
                omitted_stop = True
    decoded = decode_tokens(tokenizer, ids)
    buffered = None
    if decoded != text:
        if mode != "generation_ids":
            raise ValueError("Generation token IDs do not decode to model_response")
        buffered = terminal_stream_buffer(
            entry, tokenizer, prompt, ids, text, decoded, omitted_stop=omitted_stop
        )

    offsets = []
    end = 0
    for i in range(len(ids)):
        prefix = decode_tokens(tokenizer, ids[:i + 1])
        next_end = len(commonprefix([prefix, text]))
        if next_end < end:
            raise ValueError("Decoded token offsets are not monotone")
        offsets.append((end, next_end))
        end = next_end
    boundary = len(reasoning)
    n_reasoning = sum(end <= boundary for _, end in offsets)
    straddles = any(start < boundary < end for start, end in offsets)
    provenance = {"version": 1, "mode": mode, "omitted_terminal_stop": omitted_stop,
                  "split_char_position": boundary, "split_inside_token": straddles,
                  "straddling_token_assignment": "answer"}
    if buffered is not None:
        provenance["terminal_stream_buffer"] = buffered
    return ResponseTokens(ids, n_reasoning, offsets, provenance)


def forced_end_positions(prompt_ids, output_ids, start_ids, end_ids, budget):
    if budget is None or not start_ids or not end_ids:
        return []
    seq = prompt_ids + output_ids
    active = None
    forced = []
    i = 0
    while i < len(seq):
        if seq[i:i + len(start_ids)] == start_ids:
            active = i + len(start_ids)
            i += len(start_ids)
            continue
        if active is not None and i >= active + budget:
            if seq[i:i + len(end_ids)] != end_ids:
                raise ValueError("Thinking budget end token sequence is missing")
            forced.extend(j - len(prompt_ids) for j in range(i, i + len(end_ids))
                          if j >= len(prompt_ids))
            active = None
            i += len(end_ids)
            continue
        if seq[i:i + len(end_ids)] == end_ids:
            active = None
            i += len(end_ids)
            continue
        i += 1
    return forced


def validate_generation_greedy(entry, tokenizer, budget):
    evidence = entry.get("generation_greedy_logprobs")
    if evidence is None:
        return {"status": "unavailable", "reason": "legacy_no_generation_logprobs"}
    ids = entry.get("output_token_ids")
    prompt = entry.get("prompt_token_ids")
    if not isinstance(ids, list) or not isinstance(prompt, list):
        raise ValueError("Generation greedy audit needs exact token IDs")
    if len(evidence) != len(ids):
        raise ValueError("Generation greedy logprobs do not cover every token")
    forced = forced_end_positions(
        prompt, ids,
        encode_tokens(tokenizer, "<think>"),
        encode_tokens(tokenizer, "</think>"),
        budget,
    )
    non_argmax = []
    for i, item in enumerate(evidence):
        if item["token_id"] != ids[i]:
            raise ValueError("Generation logprob token ID differs from output token")
        selected, top = item["selected_logprob"], item["top_logprob"]
        if not all(math.isfinite(v) for v in (selected, top)) or selected > top:
            raise ValueError("Invalid generation greedy logprobs")
        if selected < top:
            non_argmax.append(i)
    unexpected = sorted(set(non_argmax) - set(forced))
    if unexpected:
        raise ValueError(f"Non-greedy generation choices outside forced tokens: {unexpected}")
    return {"status": "verified", "mode": "generation_raw_logprobs",
            "token_count": len(ids), "forced_end_positions": forced,
            "non_argmax_positions": non_argmax,
            "unexpected_non_argmax_positions": unexpected}
