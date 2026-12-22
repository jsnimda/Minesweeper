from PIL import Image

from grid_geometry.recognition.adaptive_search import (
    PreliminaryPhaseObservation, SearchResult, SearchTrial, SourceLattice,
)
from grid_geometry.recognition.boundary_planning import BoundaryTilePlan
from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
from grid_geometry.recognition.boundary_search import BoundarySearchChain, BoundarySearchObservation, BoundarySearchResult
from grid_geometry.recognition.observation_planning import prepare_observations, known_rectangle
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


def example(image=None):
    if image is None:
        image = Image.new('RGB', (200, 200), (12, 34, 56))
    initial = prepare_observations(image, (-10, 20, 70, 100), scale=.5, tile_size=(40, 40))
    retry = prepare_observations(image, (60, 80, 140, 160), scale=.5, tile_size=(40, 40))
    empty = prepare_observations(image, (240, 240, 320, 320), scale=.5, tile_size=(40, 40))
    first, second, third = initial.tiles[0], retry.tiles[0], empty.tiles[0]
    lattice = SourceLattice(10., 20., 32., 32.)
    evidence = object()  # Opaque retained evidence; no inference needed for presentation.
    trials = tuple(SearchTrial(i, .5, t.requested_box, True, t,
                              PreliminaryPhaseObservation(lattice, known_rectangle(t.known_mask), evidence),
                              1., 2.) for i, t in enumerate((first, second)))
    search = SearchResult(initial.requested_box, trials, 'accepted', .5, lattice, 0)
    plan = BoundaryTilePlan(initial, (('left', 'top'),))
    boundary = BoundarySearchResult((BoundarySearchObservation(first, evidence),
                                     BoundarySearchObservation(second, evidence),
                                     BoundarySearchObservation(third, None)),
                                    (BoundarySearchChain(0, 'left', (), 'unresolved'),
                                     BoundarySearchChain(0, 'top', (), 'unresolved')), (0,), 2, 1, 0)
    compact = BoundaryAdaptiveResult('rejected', search, plan, boundary)
    grid = GeometryResult(0, Crop(initial.requested_box, True), compact)
    result = RecognitionResult([Detection('grid', .9, (0, 20, 70, 100))], [grid])
    return result, trials, boundary


def nodes(snapshot, grid_index=0):
    return {n.id.kind: n for n in snapshot.roots[grid_index].children[0].children}
