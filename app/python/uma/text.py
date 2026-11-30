"""Encode a new instruction once while the external grid owns the binding."""

from uma.tokenizers.language import get_siglip2_models

from .vision import LINEAR, NORM, siglip_layers

ADD = "OP_MASKED_AXPY_F32"
TEXT_IMAGE = [
    ADD,
    *([NORM, LINEAR, "OP_PROMPT_ATTENTION_D64", LINEAR, NORM, LINEAR, LINEAR] * 12),
    NORM,
    ADD,
]


def text_rows(program, ids, valid, cls, destination):
    _, _, model = get_siglip2_models(destination.device)
    module = model.text_model
    b, rows = valid.shape
    # The tokenizer provides host IDs. Upload only the selected embedding rows
    # by device memcpy during binding instead of duplicating the full vocabulary.
    words = destination.new_empty(b, rows, destination.size(-1))
    vocab = module.embeddings.token_embedding.weight
    for i, sequence in enumerate(ids):
        for j, token in enumerate(sequence):
            words[i, j].copy_(vocab[token])
    pos = module.embeddings.position_embedding.weight[:rows].expand(b, -1, -1)
    hidden = destination.new_empty(words.shape)
    program.combine(pos, words, hidden)
    siglip_layers(
        program,
        module.encoder.layers,
        module.final_layer_norm,
        hidden,
        destination[:, 1:],
        valid,
    )
    program.combine(None, cls.expand(b, 1, -1), destination[:, :1])
    if [task.op for task in program.tasks] != TEXT_IMAGE:
        raise ValueError("text model differs from the owner's instruction image")
