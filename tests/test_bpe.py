from nanoforge.tokenizer.bpe import ByteLevelBPETokenizer

SAMPLE_TEXT = (
    """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles.
"""
    * 20
)


def test_roundtrip():
    tok = ByteLevelBPETokenizer()
    tok.train(SAMPLE_TEXT, vocab_size=300)
    ids = tok.encode(SAMPLE_TEXT)
    assert tok.decode(ids) == SAMPLE_TEXT


def test_roundtrip_on_unseen_text():
    tok = ByteLevelBPETokenizer()
    tok.train(SAMPLE_TEXT, vocab_size=300)
    unseen = "A completely different sentence with new words like xylophone and unicode: café."
    ids = tok.encode(unseen)
    assert tok.decode(ids) == unseen


def test_vocab_grows_with_merges():
    tok = ByteLevelBPETokenizer()
    tok.train(SAMPLE_TEXT, vocab_size=300)
    assert tok.vocab_size == 300
    assert len(tok.merges) == 300 - 256


def test_save_load_roundtrip(tmp_path):
    tok = ByteLevelBPETokenizer()
    tok.train(SAMPLE_TEXT, vocab_size=280)
    tok.save(tmp_path)
    loaded = ByteLevelBPETokenizer.load(tmp_path)
    ids_a = tok.encode(SAMPLE_TEXT[:200])
    ids_b = loaded.encode(SAMPLE_TEXT[:200])
    assert ids_a == ids_b
