"""Rank likely answer phrases, then spend remaining tokens on nearby clues."""
import re

TRIM = '.,!?;:()[]"“” '
STOP = set("the a an it this that of by in on to at he she his with its and from for was".split())
LINK = {"of", "the", "de", "van"}
UNITS = set("hundred thousand million billion trillion percent miles km inches feet meters years days century".split())


def candidates(text, scores, entities):
    # At overlapping window boundaries use the stronger of the two predictions.
    probs = [0.] * len(text)
    for (a, b), score in scores:
        for i in range(a, b):
            probs[i] = max(probs[i], score)
    recognized = [None] * len(text)
    for start, end in entities or ():
        recognized[start:end] = [start] * (end - start)

    words = list(re.finditer(r"\S+", text))
    blocks = []
    for i, word in enumerate(words):
        w = word.group().strip(TRIM)
        if not w:
            continue
        a = text.index(w, word.start(), word.end())
        score = max(probs[a:a + len(w)])
        tag = recognized[a]
        if entities is None:
            # Compact variant uses only casing, numbers and the salience model.
            if w.lower() in STOP:
                continue
            if not any(c.isdigit() for c in w) and not w[0].isupper():
                if i and w.lower() in UNITS and any(c.isdigit() for c in words[i - 1].group()):
                    score = max(score, 0.3)
                elif score < 0.75:
                    continue
                score *= 0.65
        elif tag is None:
            # Back up the tagger for unfamiliar names and dates.
            if w.lower() in STOP or not (w[0].isupper() or any(c.isdigit() for c in w)):
                continue
            score *= 0.65
        else:
            score = 0.25 + 0.75 * score

        if blocks:
            j, k, previous, last = blocks[-1]
            same_entity = tag is not None and tag == last
            adjacent = (i - k <= 3 and i - j < 9 and not words[k].group().endswith(('.', ',', ';', ':', ')'))
                        and all(m.group() in LINK for m in words[k + 1:i]))
            if same_entity or adjacent:
                blocks[-1] = (j, i, max(previous, score), tag)
                continue
        blocks.append((i, i, score, tag))
    return words, blocks


def pack(text, scores, tokenizer, budget, entities=None):
    words, blocks = candidates(text, scores, entities)

    def fragment(i, j):
        return text[words[i].start():words[j].end()].strip(TRIM)

    def render(intervals):
        spans = []
        for i, j in sorted(intervals):
            if spans and i <= spans[-1][1] + 1:
                spans[-1][1] = max(spans[-1][1], j)
            else:
                spans.append([i, j])
        output = 'Entities: (' + '|'.join(fragment(i, j) for i, j in spans) + ')'
        # Leave room for prompt boundaries without inspecting a question.
        if len(tokenizer.encode(output, add_special_tokens=False)) <= budget - 2:
            return output
        return None

    def with_cue(i, j):
        k = i
        while k > max(0, i - 2) and not words[k - 1].group().endswith(('.', ',', ';', ':')):
            k -= 1
        return k, j

    compact = entities is None
    threshold = 0.20 if compact else 0.17
    chosen, result = [], ''
    for i, j, score, _ in sorted(blocks, key=lambda x: -x[2]):
        if score < threshold:
            break
        if re.search(r"(?<!\w)" + re.escape(fragment(i, j)) + r"(?!\w)", result):
            continue
        trial = chosen + [with_cue(i, j) if compact else (i, j)]
        candidate = render(trial)
        if candidate is not None:
            chosen, result = trial, candidate

    if compact:
        return result

    # Extend the most salient phrases first. Never evict another phrase to add a cue.
    for index, span in enumerate(chosen):
        extended = with_cue(*span)
        if extended == span:
            continue
        trial = chosen.copy()
        trial[index] = extended
        candidate = render(trial)
        if candidate is not None:
            chosen, result = trial, candidate
    return result
