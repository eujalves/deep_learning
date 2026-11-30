import math

import pytest

from recsys.engagement import (EventLog, assign_variant, compare_variants, rate_by_position,
                               sample_size_per_group, summarize, two_proportion_ztest)
from recsys.evaluate import novelty


@pytest.fixture
def log(tmp_path):
    return EventLog(tmp_path / "events.db")


def _impressions(log, user, variant, n, start=1):
    log.log_many([dict(user_id=user, variant=variant, event="impressao", movie_id=100 + p, position=p)
                  for p in range(start, start + n)])


def test_assign_variant_is_deterministic_and_balanced():
    variants = ["controle", "tratamento"]
    assert assign_variant("abc", variants) == assign_variant("abc", variants)
    groups = [assign_variant(f"u{i}", variants) for i in range(2000)]
    share = groups.count("controle") / len(groups)
    assert 0.45 < share < 0.55


def test_log_and_summarize(log):
    _impressions(log, "u1", "controle", 10)
    _impressions(log, "u2", "tratamento", 10)
    log.log("u1", "controle", "quero_ver", 101, position=1)
    log.log("u2", "tratamento", "quero_ver", 101, position=1)
    log.log("u2", "tratamento", "quero_ver", 102, position=2)
    log.log("u2", "tratamento", "nao_interessa", 103, position=3)
    s = summarize(log.frame())
    assert s.loc["controle", "impressoes"] == 10
    assert s.loc["controle", "taxa_quero_ver"] == pytest.approx(0.1)
    assert s.loc["tratamento", "taxa_quero_ver"] == pytest.approx(0.2)
    assert s.loc["tratamento", "taxa_rejeicao"] == pytest.approx(0.1)
    assert s.loc["controle", "ja_vi"] == 0

    cmp = compare_variants(s)
    assert cmp["diff"] == pytest.approx(0.1)
    assert cmp["lift"] == pytest.approx(1.0)
    assert 0 < cmp["p_value"] <= 1


def test_rejects_unknown_event(log):
    with pytest.raises(ValueError):
        log.log("u", "livre", "clique_misterioso", 1)


def test_rate_by_position(log):
    _impressions(log, "u1", "livre", 3)
    _impressions(log, "u2", "livre", 3)
    log.log("u1", "livre", "quero_ver", 101, position=1)
    log.log("u2", "livre", "quero_ver", 101, position=1)
    log.log("u2", "livre", "quero_ver", 103, position=3)
    pos = rate_by_position(log.frame())
    assert pos.loc[1, "livre"] == pytest.approx(1.0)
    assert pos.loc[2, "livre"] == pytest.approx(0.0)
    assert pos.loc[3, "livre"] == pytest.approx(0.5)


def test_compare_needs_both_variants(log):
    _impressions(log, "u1", "livre", 5)
    assert compare_variants(summarize(log.frame())) is None


def test_ztest_known_values():
    z, p = two_proportion_ztest(100, 1000, 130, 1000)
    # p̂ = 0,115; EP = √(0,115·0,885·(2/1000)) ≈ 0,01427; z = 0,03 / 0,01427 ≈ 2,10
    assert z == pytest.approx(2.103, abs=0.005)
    assert p == pytest.approx(0.0355, abs=0.001)
    assert two_proportion_ztest(0, 0, 1, 10) == (0.0, 1.0)


def test_sample_size_grows_for_smaller_effects():
    n10 = sample_size_per_group(0.05, 0.10)
    n20 = sample_size_per_group(0.05, 0.20)
    assert n10 > n20 > 1000


def test_novelty():
    assert novelty(610, 610) == pytest.approx(0.0)           # todo mundo viu: nada de novo
    assert novelty(1, 610) == pytest.approx(math.log2(610))
    assert novelty(0, 610) == novelty(1, 610)                # sem nota não explode
