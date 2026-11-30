# Importance-weighted vector quantization (iVQ)

## Applicability and state

For shared-book MoE weights, collect the routed projection inputs on a pinned corpus. Weight each column's squared error by its input second moment. Fit weighted centroids and indices, then refit the row gain. The diagonal approximation can be accumulated one layer at a time.

## Prefill and decode

Calibration runs offline. Both inference phases consume the same packed indices, codewords and gains as other artifacts of that layout. The number of books and the bit allocation per layer still affect placement and dispatch.

## Validated and rejected techniques

For A.X-K2 with 10-bit layers 1–7, imatrix weighting, LS gains and separate projection books reduced KL from 0.859 to 0.788 over 22 cases (53,142 tokens, original FP8 nonexperts). Row-energy weighting plus LS gains alone gave 0.858. At equal bytes, spreading the seven wider layers reduced KL from 0.753 to 0.727 on the independent 78-case release comparison.

## Numerical constraints and performance bound

Separate routed-output error on teacher inputs from end-to-end routing drift. Report KL, next-token agreement and NLL. Fit and serving have different costs. For serving, compute bytes for the actual high planes, gains and books and use the [VQ runtime bounds](vq.md). These quality comparisons do not measure a throughput gain.

## Implementation and evidence

[Moment collection](../../../tools/vq_calib/collect_stats.py) · [Layer converter](../../../tools/vq_calib/convert_layer.py) · [Strict GVQ v2 round-trip tests](../../../tools/vq_calib/tests/test_axk2_vq_format.py) · [Calibration recipe and A.X-K2 results](calibration.md)
