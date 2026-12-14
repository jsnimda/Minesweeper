import pytest
import torch

from cell_recognition.decoding import decode_visible
from cell_recognition.losses import dual_head_cross_entropy
from cell_recognition.models import AdaptiveCellEncoder, AdaptiveSurfaceFiLMNet, DualHeadOutput


@pytest.fixture
def model():
    return AdaptiveSurfaceFiLMNet()


def cells(n=5, height=11, width=17):
    return torch.rand(n, 3, height, width, generator=torch.Generator().manual_seed(23))


@pytest.mark.parametrize('height,width', [(size, size) for size in range(8, 33)]
                         + [(8, 32), (32, 8), (9, 17), (31, 10), (12, 25)])
def test_supported_dimensions(model, height, width):
    with torch.no_grad():
        output = model(cells(2, height, width), torch.tensor([0, 2]), torch.ones(2, dtype=torch.bool))
    assert isinstance(output, DualHeadOutput)
    assert output.surface_logits.shape == (2, 2)
    assert output.content_logits.shape == (2, 15)
    assert all(torch.isfinite(logits).all() for logits in output)


@pytest.mark.parametrize('shape', [(3, 8, 8), (2, 1, 8, 8), (2, 4, 8, 8),
                                   (2, 3, 7, 8), (2, 3, 8, 7), (2, 3, 33, 8),
                                   (2, 3, 8, 33), (2, 3, 8, 8, 1)])
def test_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError, match='NCHW RGB'):
        AdaptiveCellEncoder()(torch.zeros(shape))


@pytest.mark.parametrize('dtype', [torch.uint8, torch.int64, torch.bool])
def test_rejects_nonfloating_input(dtype):
    with pytest.raises(TypeError, match='floating-point RGB'):
        AdaptiveCellEncoder()(torch.zeros(1, 3, 8, 8, dtype=dtype))


def test_encoder_stages_pooling_and_parameter_count(model):
    encoder = model.encoder
    assert isinstance(encoder, AdaptiveCellEncoder)
    with torch.no_grad():
        fine = encoder.block1(cells(2))
        intermediate = encoder.block2(fine)
        deep = encoder.block3(intermediate)
        assert fine.shape == (2, 16, 11, 17)
        assert intermediate.shape == (2, 32, 6, 9)
        assert deep.shape == (2, 64, 3, 5)
        pooled = [pool(x).flatten(1) for pool, x in zip(
            (encoder.pool1, encoder.pool2, encoder.pool3), (fine, intermediate, deep))]
        assert [x.shape for x in pooled] == [(2, 256), (2, 128), (2, 256)]
        expected = encoder.projection(torch.cat(pooled, dim=1))
        torch.testing.assert_close(model.encode_cells(cells(2)), expected)
        assert expected.shape == (2, 128)
    assert sum(p.numel() for p in encoder.parameters()) == 117_200
    assert sum(p.numel() for p in model.parameters()) == 193_441


def test_identity_film_and_raw_logits(model):
    embeddings = model.encode_cells(cells())
    offsets = torch.tensor([0, 2, 5])
    assert torch.count_nonzero(model.film.weight) == 0
    assert torch.count_nonzero(model.film.bias) == 0
    for context in (torch.randn(2, 128), torch.randn(2, 128) * 20):
        torch.testing.assert_close(model.classify_surface(embeddings, context, offsets),
                                   model.surface_head(model.surface_projection(embeddings)), rtol=0, atol=0)
    assert model.encode_content(embeddings).shape == (5, 128)
    torch.testing.assert_close(model.classify_content(embeddings),
                               model.content_head(model.encode_content(embeddings)))
    with torch.no_grad():
        model.surface_head.weight.zero_()
        model.surface_head.bias.copy_(torch.tensor([-2., 3.]))
        model.content_head.weight.zero_()
        model.content_head.bias.copy_(torch.arange(15.) - 7)
    output = model(cells(), offsets, torch.ones(5, dtype=torch.bool))
    torch.testing.assert_close(output.surface_logits, torch.tensor([-2., 3.]).expand(5, -1))
    torch.testing.assert_close(output.content_logits, (torch.arange(15.) - 7).expand(5, -1))
    assert decode_visible(output).visible_predictions.shape == (5,)


def controlled_model():
    model = AdaptiveSurfaceFiLMNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        # Board context feature 0 is the mean of embedding feature 0.
        model.context_projection[0].weight[0, 0] = 1
        # Surface and content features both read local embedding feature 0.
        model.surface_projection[0].weight[0, 0] = 1
        model.content_projection[0].weight[0, 0] = 1
        model.content_head.weight[0, 0] = 1
        model.surface_head.weight[0, 0] = 1
        # gamma = 1 + context[0], beta = 2 * context[0].
        model.film.weight[0, 0] = 1
        model.film.weight[64, 0] = 2
    return model


def test_context_modulates_surface_but_not_content_and_excludes_invalid():
    model = controlled_model()
    embeddings = torch.zeros(5, 128)
    embeddings[:, 0] = torch.tensor([1., 3., 100., 5., 7.])
    offsets = torch.tensor([0, 3, 5])
    valid = torch.tensor([True, True, False, True, True])
    context = model.aggregate_context(embeddings, offsets, valid)
    torch.testing.assert_close(context[:, 0], torch.tensor([2., 6.]))
    surface = model.classify_surface(embeddings, context, offsets)
    torch.testing.assert_close(surface[:, 0], torch.tensor([7., 13., 304., 47., 61.]))
    content = model.classify_content(embeddings)
    changed = embeddings.clone()
    changed[1, 0] = 5
    changed[2, 0] = -999
    new_context = model.aggregate_context(changed, offsets, valid)
    torch.testing.assert_close(new_context[:, 0], torch.tensor([3., 6.]))
    new_surface = model.classify_surface(changed, new_context, offsets)
    assert new_surface[0, 0] == 10
    torch.testing.assert_close(new_surface[3:], surface[3:])
    torch.testing.assert_close(model.classify_content(changed)[[0, 3, 4]], content[[0, 3, 4]])
    changed_only_invalid = embeddings.clone()
    changed_only_invalid[2] = -999
    torch.testing.assert_close(model.aggregate_context(changed_only_invalid, offsets, valid), context)
    # A fixed local embedding reacts to different contexts on the surface only.
    torch.testing.assert_close(model.classify_content(embeddings), content)


def test_context_uses_population_std(model):
    with torch.no_grad():
        model.context_projection[0].weight.zero_()
        model.context_projection[0].bias.zero_()
        model.context_projection[0].weight[0, 0] = 1
        model.context_projection[0].weight[1, 128] = 1
    embeddings = torch.zeros(4, 128)
    embeddings[:, 0] = torch.tensor([2., 6., 100., 3.])
    context = model.aggregate_context(embeddings, torch.tensor([0, 3, 4]),
                                      torch.tensor([True, True, False, True]))
    torch.testing.assert_close(context[:, :2], torch.tensor([[4., 2.], [3., 0.]]))


def test_surface_gradient_uses_only_own_valid_board_content_gradient_is_local():
    model = controlled_model()
    embeddings = torch.ones(5, 128, requires_grad=True)
    offsets = torch.tensor([0, 3, 5])
    valid = torch.tensor([True, True, False, True, True])
    context = model.aggregate_context(embeddings, offsets, valid)
    model.classify_surface(embeddings, context, offsets)[0, 0].backward()
    assert embeddings.grad[1, 0] > 0
    assert torch.count_nonzero(embeddings.grad[2:]) == 0
    assert torch.isfinite(embeddings.grad).all()
    embeddings.grad.zero_()
    model.classify_content(embeddings)[0, 0].backward()
    assert embeddings.grad[0, 0] > 0
    assert torch.count_nonzero(embeddings.grad[1:]) == 0


def test_finite_gradients_with_uniform_and_singleton_boards(model):
    # Equal images produce zero within-board variance; include a singleton.
    images = cells(1).expand(4, -1, -1, -1).clone().requires_grad_()
    offsets = torch.tensor([0, 1, 4])
    valid = torch.tensor([True, True, False, True])
    # Enable non-identity conditioning so gradients also reach context projection.
    with torch.no_grad():
        model.film.weight.fill_(0.01)
    output = model(images, offsets, valid)
    loss = dual_head_cross_entropy(output, torch.ones(4, dtype=torch.long),
                                   torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.bool), valid)
    assert torch.isfinite(loss.loss)
    loss.loss.backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
    assert torch.isfinite(images.grad).all()


def test_empty_valid_board_raises(model):
    with pytest.raises(ValueError, match='Board 1.*2:5'):
        model(cells(), torch.tensor([0, 2, 5]), torch.tensor([True, True, False, False, False]))


@pytest.mark.parametrize('offsets', [torch.tensor([0, 0, 5]), torch.tensor([1, 5]),
                                    torch.tensor([0, 4]), torch.tensor([0., 5.])])
def test_invalid_offsets_raise(model, offsets):
    embeddings = torch.ones(5, 128)
    with pytest.raises(ValueError):
        model.aggregate_context(embeddings, offsets, torch.ones(5, dtype=torch.bool))
    with pytest.raises(ValueError):
        model.classify_surface(embeddings, torch.ones(1, 128), offsets)


def test_invalid_context_and_embedding_shapes_raise(model):
    with pytest.raises(ValueError, match='board context'):
        model.classify_surface(torch.ones(5, 128), torch.ones(2, 64), torch.tensor([0, 2, 5]))
    with pytest.raises(ValueError, match='board context'):
        model.classify_surface(torch.ones(5, 128), torch.ones(1, 128), torch.tensor([0, 2, 5]))
    with pytest.raises(ValueError, match='cell embeddings'):
        model.classify_content(torch.ones(5, 64))
    with pytest.raises(ValueError, match='cell embeddings'):
        model.aggregate_context(torch.ones(5, 64), torch.tensor([0, 5]), torch.ones(5, dtype=torch.bool))


@pytest.mark.parametrize("aggregation", ["mean_std", "min_max"])
def test_separate_operations_chunking_and_cached_update_match_full_forward(aggregation):
    model = AdaptiveSurfaceFiLMNet(context_aggregation=aggregation).eval()
    images = cells()
    offsets = torch.tensor([0, 2, 5])
    valid = torch.tensor([True, False, True, True, True])
    with torch.no_grad():
        # Exercise learned context, not only the identity-initialized model.
        model.film.weight.normal_(0, 0.1)
        original = model(images, offsets, valid)
        embeddings = model.encode_cells(images)
        chunked = torch.cat([model.encode_cells(chunk) for chunk in images.split(2)])
        torch.testing.assert_close(chunked, embeddings, rtol=1e-5, atol=1e-6)
        context = model.aggregate_context(chunked, offsets, valid)
        composed = DualHeadOutput(model.classify_surface(chunked, context, offsets),
                                  model.classify_content(chunked))
        for actual, expected in zip(composed, original):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        changed = images.clone()
        changed[3] = 1 - changed[3]
        chunked[3:4] = model.encode_cells(changed[3:4])
        new_context = model.aggregate_context(chunked, offsets, valid)
        fresh = model(changed, offsets, valid)
        torch.testing.assert_close(model.classify_surface(chunked, new_context, offsets),
                                   fresh.surface_logits, rtol=1e-5, atol=1e-6)
        cached_content = original.content_logits.clone()
        cached_content[3:4] = model.classify_content(chunked[3:4])
        torch.testing.assert_close(cached_content, fresh.content_logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fresh.surface_logits[:2], original.surface_logits[:2])


def test_min_max_masking_and_duplicate_invariance():
    model = AdaptiveSurfaceFiLMNet(context_aggregation="min_max")
    model.context_projection = torch.nn.Identity()
    embeddings = torch.zeros(5, 128)
    embeddings[:, 0] = torch.tensor([2., 6., -100., 3., 9.])
    context = model.aggregate_context(embeddings, torch.tensor([0, 3, 5]),
                                      torch.tensor([True, True, False, True, True]))
    torch.testing.assert_close(context[:, [0, 128]], torch.tensor([[2., 6.], [3., 9.]]))
    duplicated = embeddings[[0, 1, 0, 1, 2]]
    repeated = model.aggregate_context(duplicated, torch.tensor([0, 5]),
                                       torch.tensor([True, True, True, True, False]))
    torch.testing.assert_close(repeated[0], context[0])
    with pytest.raises(ValueError, match="no extraction-valid"):
        model.aggregate_context(embeddings, torch.tensor([0, 5]), torch.zeros(5, dtype=torch.bool))
