from pathlib import Path
import kenlm

ARPA = (
    "\\data\\\n"
    "ngram 1=5\n"
    "ngram 2=3\n\n"
    "\\1-grams:\n"
    "-1.0\t<unk>\n"
    "-99\t<s>\t-0.3\n"
    "-0.5\t</s>\n"
    "-0.7\thello\t-0.2\n"
    "-0.8\tworld\t-0.1\n\n"
    "\\2-grams:\n"
    "-0.2\t<s> hello\n"
    "-0.1\thello world\n"
    "-0.3\tworld </s>\n\n"
    "\\end\\\n"
)


def test_score_and_state_transitions(tmp_path: Path):
    arpa_path = tmp_path / "tiny.arpa"
    arpa_path.write_text(ARPA, encoding="utf-8")
    model = kenlm.Model(str(arpa_path))
    assert model.order == 2
    s1, s2 = kenlm.State(), kenlm.State()
    model.BeginSentenceWrite(s1)
    p_hello = model.BaseScore(s1, "hello", s2)
    p_world = model.BaseScore(s2, "world", s1)
    p_eos = model.BaseScore(s1, "</s>", s2)
    total = model.score("hello world")
    assert abs((p_hello + p_world + p_eos) - total) < 1e-5
    full = list(model.full_scores("hello world"))
    assert len(full) == 3
    assert all(not oov for _, _, oov in full)
