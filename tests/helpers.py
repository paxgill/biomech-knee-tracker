from screener.geometry import make_baseline
from screener.stations import by_slug
from screener.synth import Figure, Person, record

SLUGS = list(by_slug())


def run(slug, person=None, fps=30, noise=0.0, seed=0, change=None):
    """Scores a simulated person. change(track) can damage the track first."""
    figure, station = Figure(person or Person()), by_slug()[slug]
    baseline = make_baseline(record(figure, fps=fps, noise_px=noise, seed=seed + 100))
    track = record(figure, station, fps=fps, noise_px=noise, seed=seed)
    if change:
        track = change(track) or track
    return station.score(track, baseline)


def part(result, key):
    return next(c for c in result["components"] if c["key"] == key)
