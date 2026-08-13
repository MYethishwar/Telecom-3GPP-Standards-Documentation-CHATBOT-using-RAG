import pytest

from tgpp_rag.index.sparse import BM25Encoder, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("The AMF shall select an SMF.") == [
        "the",
        "amf",
        "shall",
        "select",
        "an",
        "smf",
    ]


def test_encode_before_fit_raises():
    encoder = BM25Encoder()
    with pytest.raises(RuntimeError):
        encoder.encode_document("some text")


def test_rare_term_scores_higher_than_common_term():
    corpus = [
        "the AMF shall select an SMF for the PDU session",
        "the AMF shall page the UE when downlink data arrives",
        "the AMF shall forward the NAS message to the SMF",
        "the gNB reports radio measurements to the AMF",
    ]
    encoder = BM25Encoder()
    encoder.fit(corpus)

    doc_vec = encoder.encode_document(corpus[0])
    idf_by_index = dict(zip(doc_vec.indices, doc_vec.values, strict=True))

    amf_weight = idf_by_index[encoder.vocab["amf"]]  # appears in all 4 docs
    smf_weight = idf_by_index[encoder.vocab["smf"]]  # appears in 2 of 4 docs
    assert smf_weight > amf_weight


def test_query_encoding_ignores_out_of_vocabulary_terms():
    encoder = BM25Encoder()
    encoder.fit(["the AMF shall select an SMF"])
    vec = encoder.encode_query("what does the gNB do with holographic teleportation")
    # "gnb" and "holographic" etc. never appeared at fit time.
    assert vec.indices == [] or all(i in encoder.vocab.values() for i in vec.indices)


def test_save_and_load_round_trip(tmp_path):
    encoder = BM25Encoder()
    encoder.fit(["the AMF shall select an SMF", "the SMF shall select a UPF"])
    path = tmp_path / "bm25.json"
    encoder.save(path)

    loaded = BM25Encoder.load(path)
    original = encoder.encode_document("the AMF shall select an SMF")
    restored = loaded.encode_document("the AMF shall select an SMF")
    assert original.indices == restored.indices
    assert original.values == pytest.approx(restored.values)
