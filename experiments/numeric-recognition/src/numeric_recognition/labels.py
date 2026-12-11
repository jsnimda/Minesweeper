"""Stable character IDs for exact numeric display transcription."""

CHARACTERS = tuple("0123456789-:")
CTC_BLANK_INDEX = len(CHARACTERS)
NUM_CLASSES = len(CHARACTERS) + 1
_CHARACTER_TO_ID = {character: index for index, character in enumerate(CHARACTERS)}


def encode_text(text: str) -> tuple[int, ...]:
    """Encode the literal display text, without parsing or normalizing it."""
    if not isinstance(text, str):
        raise TypeError("Expected a string transcription")
    try:
        return tuple(_CHARACTER_TO_ID[character] for character in text)
    except KeyError as error:
        raise ValueError(f"Unsupported numeric character: {error.args[0]!r}") from error
