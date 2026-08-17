from image_watermark_toolkit.payload import MAX_TEXT_BYTES, decode_codeword, encode_codeword


def test_round_trip():
    text = "camera-20260817"
    assert decode_codeword(encode_codeword(text)) == text


def test_exact_max_length():
    text = "x" * MAX_TEXT_BYTES
    assert decode_codeword(encode_codeword(text)) == text


def test_reject_too_long():
    try:
        encode_codeword("x" * (MAX_TEXT_BYTES + 1))
    except ValueError:
        return
    assert False, "expected ValueError"


def test_rs_corrects_six_byte_errors():
    text = "robust-test"
    codeword = bytearray(encode_codeword(text))
    for i in (0, 3, 7, 12, 20, 27):
        codeword[i] ^= 0xA5
    assert decode_codeword(bytes(codeword)) == text
