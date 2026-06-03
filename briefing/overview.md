# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

MILO is a mesh-in-the-loop Gaussian splatting method for surface
reconstruction. It uses Gaussian parameters to generate Delaunay pivots,
extracts a differentiable mesh with marching tetrahedra during optimization,
and regularizes the volumetric and surface representations to agree.

This workspace packages the official MILo code and a compact synthetic
benchmark that runs the paper's core mesh extraction loop at small scale.
