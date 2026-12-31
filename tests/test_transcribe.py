from pipeline.diarize import Turn
from pipeline.models import Word
from pipeline.transcribe import MAX_UTTERANCE_SEC, assign_speakers, build_utterances
from tests.conftest import sentence


def test_utterances_split_on_sentence_speaker_and_pause():
    words = (sentence(0, 2, "Halo semua. Apa kabar?", "S1") + sentence(2.1, 3, "baik banget", "S2")
             + sentence(4.5, 5, "terus gimana", "S2"))
    assert [(u.speaker, u.text) for u in build_utterances(words)] == [
        ("S1", "Halo semua."), ("S1", "Apa kabar?"), ("S2", "baik banget"), ("S2", "terus gimana")]


def test_abbreviation_does_not_split_but_slang_is_kept_raw():
    assert [u.text for u in build_utterances(sentence(0, 3, "kata dr. budi gapapa cuy, wes ngono wae."))] == [
        "kata dr. budi gapapa cuy, wes ngono wae."]


def test_unpunctuated_speech_is_split_at_the_biggest_gap():
    words = sentence(0, 14, "kata " * 28) + sentence(14.5, 24, "lagi " * 20)
    utts = build_utterances(words)
    assert [u.words[0].text for u in utts] == ["kata", "lagi"]
    assert all(u.end - u.start <= MAX_UTTERANCE_SEC for u in utts)


def test_speakers_are_labelled_in_order_and_single_word_glitches_fixed():
    words = sentence(0, 4, "satu dua tiga empat", None) + sentence(5, 7, "lima enam", None)
    # Pembicara 7 "mencuri" kata ketiga; 3 bicara belakangan.
    assign_speakers(words, [Turn(0, 2, 7), Turn(2, 3, 3), Turn(3, 4, 7), Turn(5, 7, 3)])
    assert [w.speaker for w in words] == ["S1"] * 4 + ["S2"] * 2


def test_last_word_of_a_sentence_stays_with_its_speaker():
    words = sentence(0, 3, "masuk ke topik pertama.", None) + sentence(3.1, 6, "Oke siap lanjut ya.", None)
    assign_speakers(words, [Turn(0, 2.2, 0), Turn(2.2, 6, 1)])
    assert [w.speaker for w in words] == ["S1"] * 4 + ["S2"] * 4


def test_word_outside_any_turn_uses_the_nearest_one():
    words = [Word(start=0, end=1, text="a", prob=1), Word(start=4.2, end=4.4, text="b", prob=1)]
    assign_speakers(words, [Turn(0, 1, 0), Turn(4.5, 6, 1)])
    assert [w.speaker for w in words] == ["S1", "S2"]
