from docqa.text import normalize, split_sentences, stem, tokenize


def test_normalize_strips_croatian_diacritics():
    assert normalize("Čćšžđ ČĆŠŽĐ") == "ccszd ccszd"


def test_tokenize_matches_with_and_without_diacritics():
    assert tokenize("koliko košta popravak", stem_len=5) == tokenize("koliko kosta popravak", stem_len=5)


def test_tokenize_drops_stopwords_but_keeps_numbers():
    assert tokenize("Koliko košta 15 EUR?", stem_len=0) == ["kosta", "15", "eur"]


def test_stem_truncates_only_long_alphabetic_tokens():
    assert stem("popravak", 5) == "popra"
    assert stem("popravka", 5) == "popra"
    assert stem("eur", 5) == "eur"
    assert stem("385", 2) == "385"  # numbers are never truncated
    assert stem("popravak", 0) == "popravak"  # 0 disables stemming


def test_split_sentences():
    assert split_sentences("Prva rečenica. Druga  rečenica!\nTreća?") == [
        "Prva rečenica.",
        "Druga rečenica!",
        "Treća?",
    ]
