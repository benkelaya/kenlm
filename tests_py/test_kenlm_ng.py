from pathlib import Path
import kenlm

ARPA = """\data\
ngram 1=5
ngram 2=3

\1-grams:
-1.0	<unk>
-99	<s>	-0.3
-0.5	</s>
-0.7	hello	-0.2
-0.8	world	-0.1

\2-grams:
-0.2	<s> hello
-0.1	hello world
-0.3	world </s>

\end\
"""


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
