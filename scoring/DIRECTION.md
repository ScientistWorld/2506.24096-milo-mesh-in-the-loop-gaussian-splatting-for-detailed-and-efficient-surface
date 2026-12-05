# Direction

Work on multi-view surface reconstruction that turns an optimised
image-based scene representation into an explicit, compact triangle mesh, and
lets the surface itself take part in the optimisation. Promising directions
are where the current reference falls short on this benchmark: accuracy at a
sub-pixel tolerance, clean surfaces without spurious fragments, and thin parts
(legs, rods, sheets, leaves) that are easily eroded.

Out of scope: retrieving or fitting known CAD models, learned shape priors
trained on the benchmark's source dataset, hedging with several surfaces in one
mesh, and anything that reads the ground truth or the hidden evaluator.
