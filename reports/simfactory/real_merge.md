# Real-data merge check: frozen global merge vs within-block NMS

## Answer

1. On real recordings, the NMS merge with chosen radius 100 um does not help reliably: the 95% interval over insertions includes zero (point estimate slightly negative) (validation, 6 insertions; pooled channel-consistent F1 0.565 frozen vs 0.559 chosen; difference -0.0058, 95% CI [-0.0113, +0.0009]).
2. The 100 um variant: difference -0.0058, 95% CI [-0.0113, +0.0009] against frozen (same validation insertions).
3. Duplicates: 10.4% of sorter spikes get two or more detections within 0.5 ms and 150 um under the frozen merge, 18.1% under the chosen radius.
4. Uncertainty: 6 validation insertions (of 12 calibration insertions used to choose the radius; 0 of 18 insertions excluded by the clock rule). Intervals resample insertions, not spikes, so they are wide.
5. Main caveat: the sorter is an incomplete reference and each insertion scores only 5 x 0.9 s of data (about 4.5 s) (chance F1 of the frozen merge is 0.222 against a shifted reference, true F1 0.565). Duplicates here count any two detections near a sorter spike, which includes distinct neighbouring units, so the duplicate rise is an upper bound on harm. Extra detections that NMS keeps are matched to sorter spikes at 30.5% versus 17.8% chance.

Merge scope. Frozen `global`: time-only within each 32-site block, then cross-block dedupe (0.5 ms, 100 um). Not whole-probe. Variants `nms<R>` change only the within-block merge (0.5 ms AND R um). Blocks, CAR, noise, thresholds and the cross-block dedupe are identical for every variant.

## Validation (held out; radius chosen on calibration only)

| variant | F1 all (1 ms, 100 um) | F1 good | chance F1 (shift mean) | F1 at 0.5 ms | dup frac all | dup frac good |
|---|---|---|---|---|---|---|
| global (frozen) | 0.565 | 0.225 | 0.222 | 0.544 | 10.4% | 12.7% |
| nms100 | 0.559 | 0.212 | 0.226 | 0.540 | 18.1% | 20.4% |

Paired bootstrap over insertions, F1 difference against frozen:

| variant | diff (F1, pooled) | 95% CI | insertions resampled |
|---|---|---|---|
| nms100 | -0.0058 | [-0.0113, +0.0009] | 6 |

## Calibration sweep (choice of radius; calibration insertions only)

| variant | pooled F1 all | F1 good | chance F1 | dup frac all |
|---|---|---|---|---|
| global | 0.598 | 0.270 | 0.300 | 13.0% |
| nms50 | 0.574 | 0.214 | 0.298 | 44.3% |
| nms75 | 0.600 | 0.239 | 0.309 | 31.2% |
| nms100 | 0.602 | 0.250 | 0.310 | 23.6% |
| nms150 | 0.600 | 0.262 | 0.306 | 11.7% |
| nms200 | 0.598 | 0.268 | 0.302 | 10.0% |

Chosen: **nms100** (highest calibration F1 among the radii; ties to the smaller radius). The four radii 75-200 um lie within 0.004 F1 of each other on calibration, so the choice of radius is within noise.

## Extra detections (kept by NMS, dropped by global) and dropped ones

Validation. `matched` = channel-consistent match to a sorter spike; `chance` = same test against the shifted reference, averaged over 3 shifts.

| variant | extras | extra matched | extra chance | extra median sigma | dropped | dropped matched |
|---|---|---|---|---|---|---|
| nms50 | 25417 | 29.8% | 15.4% | 4.51 | 1287 | 52.2% |
| nms75 | 13749 | 31.1% | 17.3% | 4.44 | 1625 | 51.8% |
| nms100 | 10187 | 30.5% | 17.8% | 4.43 | 1865 | 52.0% |
| nms150 | 5456 | 32.7% | 18.7% | 4.41 | 2224 | 48.4% |
| nms200 | 3020 | 35.4% | 18.9% | 4.40 | 2361 | 46.3% |

## Duplicates (sorter spikes with 2+ detections within 0.5 ms and 150 um), validation

| variant | n sorter spikes | dup frac all |
|---|---|---|
| global | 46252 | 10.4% |
| nms50 | 46252 | 39.4% |
| nms75 | 46252 | 24.6% |
| nms100 | 46252 | 18.1% |
| nms150 | 46252 | 8.4% |
| nms200 | 46252 | 7.4% |

## Local activity (sorter spikes within 0.5 ms on the same 32-site block, excluding self), validation

Recall = matched sorter spikes / sorter spikes in the bin. Precision = matched detections / detections in the bin (bin of a detection = sorter spikes within 0.5 ms on its block).

| variant | activity | sorter spikes | recall | dup frac | detections | precision |
|---|---|---|---|---|---|---|
| global | 0 | 34882 | 87.2% | 6.8% | 48503 | 4.3% |
| global | 1 | 9047 | 64.2% | 18.3% | 31751 | 93.0% |
| global | 2 | 1861 | 54.2% | 33.9% | 5071 | 96.4% |
| global | 3+ | 462 | 42.9% | 37.7% | 966 | 97.9% |
| nms100 | 0 | 34882 | 88.9% | 11.8% | 51428 | 3.7% |
| nms100 | 1 | 9047 | 76.2% | 33.9% | 35184 | 85.4% |
| nms100 | 2 | 1861 | 66.3% | 50.6% | 6650 | 92.2% |
| nms100 | 3+ | 462 | 55.2% | 56.5% | 1351 | 94.8% |

## Insertions

| split | pid | subject | probe | lag (converted) ms | window z (+-1 ms) | aligned | sorter spikes scored | F1 frozen | F1 chosen |
|---|---|---|---|---|---|---|---|---|---|
| calibration | a6fe3779 | DY_018 | probe00 | +0.05 | 31.5 | yes | 14900 | 0.628 | 0.632 |
| calibration | f211d54e | CSH_ZAD_026 | probe01 | +0.05 | 28.9 | yes | 12794 | 0.647 | 0.659 |
| calibration | 4431f9fd | NYU-40 | probe00 | -0.05 | 26.3 | yes | 33712 | 0.605 | 0.638 |
| calibration | 07abb39b | DY_009 | probe00 | +0.05 | 27.1 | yes | 11663 | 0.608 | 0.609 |
| calibration | 00c425fd | NR_0024 | probe00 | -0.15 | 126.8 | yes | 7909 | 0.463 | 0.474 |
| calibration | a5f2ec22 | ZFM-02368 | probe01 | +0.05 | 92.2 | yes | 15314 | 0.660 | 0.674 |
| calibration | 5a2f99aa | ZM_2241 | probe01 | -0.05 | 23.9 | yes | 8985 | 0.566 | 0.551 |
| calibration | 8f2e16c4 | ZM_1897 | probe00 | +0.05 | 51.0 | yes | 8748 | 0.619 | 0.615 |
| calibration | f142d2c6 | ibl_witten_18 | probe00 | +0.05 | 44.7 | yes | 7899 | 0.565 | 0.555 |
| calibration | 22609d51 | PL050 | probe01 | +0.05 | 29.3 | yes | 8709 | 0.576 | 0.570 |
| calibration | 6358854e | UCLA034 | probe00 | -0.05 | 16.6 | yes | 12668 | 0.606 | 0.598 |
| calibration | 24149f5c | MFD_07 | probe00 | +0.05 | 16.8 | yes | 14638 | 0.580 | 0.572 |
| validation | 8ac7e5d5 | ZFM-01935 | probe00 | +0.05 | 16.9 | yes | 11361 | 0.625 | 0.633 |
| validation | 6a22a5b4 | KS023 | probe01 | +0.05 | 25.7 | yes | 4343 | 0.453 | 0.444 |
| validation | 5bfcf68f | PL030 | probe00 | -0.05 | 19.2 | yes | 5334 | 0.457 | 0.443 |
| validation | eb7e9f3f | NR_0027 | probe01 | +0.05 | 28.3 | yes | 8362 | 0.604 | 0.599 |
| validation | 68f5f1e4 | SWC_061 | probe00 | +0.05 | 26.1 | yes | 7206 | 0.594 | 0.586 |
| validation | dab512bd | DY_016 | probe00 | +0.05 | 27.9 | yes | 9646 | 0.597 | 0.587 |

Clock check (converted vs not converted; ±20 ms converted, ±2 s not converted):

| pid | converted peak lag ms | not converted: peak lag ms | not converted: peak / median |
|---|---|---|---|
| a6fe3779 | +0.1 | -8 | 1.1 |
| f211d54e | +0.1 | -8 | 1.5 |
| 4431f9fd | -0.0 | +1184 | 1.1 |
| 07abb39b | +0.1 | -4 | 1.1 |
| 00c425fd | -0.1 | -12 | 2.2 |
| a5f2ec22 | +0.1 | -634 | 1.2 |
| 5a2f99aa | -0.0 | -0 | 1.1 |
| 8f2e16c4 | +0.1 | +0 | 1.3 |
| f142d2c6 | +0.1 | -740 | 1.2 |
| 22609d51 | +0.1 | -10 | 1.1 |
| 6358854e | -0.0 | +2 | 1.2 |
| 24149f5c | +0.1 | +2000 | 1.2 |
| 8ac7e5d5 | +0.1 | -1740 | 1.1 |
| 6a22a5b4 | +0.1 | -6 | 1.1 |
| 5bfcf68f | -0.0 | +704 | 1.1 |
| eb7e9f3f | +0.1 | +896 | 1.2 |
| 68f5f1e4 | +0.1 | -6 | 1.1 |
| dab512bd | +0.1 | +1914 | 1.1 |

## Clock check rule

Rule used: aligned if argmax lag within +-1.0 ms and Poisson z of the +-1.0 ms window vs the 5.0-20.0 ms baseline >= 5.0. Every insertion passes; converted peaks lie within 0.15 ms of zero. A first rule (peak/baseline >= 3 per 0.1 ms bin) was dropped after the first insertion: it would have excluded 17 of 18 insertions although the peak was at zero, because a correct alignment cannot reach that ratio with 0.1 ms bins and ~1300 sorter spikes/s. Its verdict is kept as `aligned_ratio_rule` in the JSON.


## Command, downloads and checks

Command: `data/calib-venv/bin/python -m simfactory.calibrate.real_merge --prepare; OPENBLAS_NUM_THREADS=1 .venv/bin/python -m simfactory.calibrate.real_merge`

Runtime 935.4 s. New downloads 626371634 bytes (597.4 MiB) against a 943718400 byte budget.
Frozen detector: `detector-v2.0 (real_v2)`, verified to equal `evaluate.detect` on every chunk.

| pid | chunk | bytes | sha256 |
|---|---|---|---|
| a6fe3779 | 640 | 8819313 | 842ec045539945bd38c05e3b6584c3922acec981e5ff5d97f012f1c6465a41b9 |
| a6fe3779 | 720 | 8766777 | 07f8e37d388db7ffb7f608ce86ed920b8747c8bbe37add712a033800f47e6b17 |
| a6fe3779 | 750 | 9039949 | bb96f8d5163ef6fb64052ff403c36444fcc6c1821d9e5b5324ac3e09ca48fc6c |
| a6fe3779 | 800 | 8812449 | 3cea8c8033530998701546e6908c6ce7147ffdb1f2e16c9ef51c1e293a17c3c4 |
| a6fe3779 | 880 | 9043828 | 694f26c1ea849247a10cde7aefd71f3cf59f4eb5593f401ba1f2dec104c7178b |
| f211d54e | 640 | 8971039 | 699522897e33d6a3638c790455a4fb6492dea3326f77f4b362769836c59ff032 |
| f211d54e | 720 | 8632053 | 08736d21915fbe97682a879b21eaa6d6029472735a2eacb5b3c17660f8eba882 |
| f211d54e | 750 | 8776207 | 3b8e618b4b59f0bb782e9dba465f04b24776e37e8a54cfa13598fafb2b5549a2 |
| f211d54e | 800 | 8712693 | 991870b6bffb2982cd20579bc3b1c5d667fbfb26a6e5488646e8c0469f50632c |
| f211d54e | 880 | 8782281 | 65bd78dbeaba388acead3c17e86425274222059527a170d39c9f0478cafeaa12 |
| 4431f9fd | 640 | 10407229 | dbdd4424f2bbbc0c2592f8729576362637bac3604cc63eac6db710063c13873c |
| 4431f9fd | 720 | 10340613 | 17607e9393d32ce24b5c99de5693163289fc278929d2f2d0812888e7a9eed57e |
| 4431f9fd | 750 | 10197382 | c82d43da042548a8615580a15d20e956de7c12f159b8b382cfc66605e6691a27 |
| 4431f9fd | 800 | 9942666 | 3693d3f388f900f4b3e5b57dc43a8a296540d6c9e56e08065158bee8544802ac |
| 4431f9fd | 880 | 10025355 | 3fdcd67f8185b938741005ac7c62ee6a31f0c3d778d505e547b50b9847611785 |
| 07abb39b | 640 | 8758333 | 1e912f86c4c8392627584978e88a4e37cf39ac0c6e7fcdff3997ef727aa816a6 |
| 07abb39b | 720 | 8913601 | ee21f3ef9397e9fc9e45b9bd6de8461d5df6839bc3e9aaea644a4c31556d341d |
| 07abb39b | 750 | 8726366 | 2d4fe1e0a50a61a48c80e671bc15c9aeb8352caa4584113e032310920a925bd7 |
| 07abb39b | 800 | 8700892 | d986369fcbb6fc66f5f19112ff1fd449c8d588fbaf30a5445d16563e8bd45a63 |
| 07abb39b | 880 | 8851217 | 88f924fda49473fd5bc49aed44e4010766c63257db911ce5b5f04c343190384d |
| 00c425fd | 640 | 8668624 | db30f02e77d245282211bebb049cce3e9c2b4b0c8d7c155329b14b8789481178 |
| 00c425fd | 720 | 9357395 | 84d4bba704558a3f3fe9849a734a4c99683fb458431ffa4e2737a6487c900c89 |
| 00c425fd | 750 | 9692250 | b5e5be34eacb61244c45a38afd91112d3e3b1227c6b542f5fca2631f7c645327 |
| 00c425fd | 800 | 9636606 | 33ec613b84eb7e0e43a2c9a865c7ffb278639d34de2705691be9152f59a88dc2 |
| 00c425fd | 880 | 8693082 | c450397cd5e497d9fb14c2f5b8b41e821d85eef196faddef323b64b0d3de9fe0 |
| a5f2ec22 | 640 | 8504058 | 364079d91607b04c39df62193e9236f4d2d2b3f5d207ad4247e1695fedbdd7d4 |
| a5f2ec22 | 720 | 8579662 | 0eff36b75133ccd5d6700eaa679b874cd3871b6d5c89d01c10a32467a283313a |
| a5f2ec22 | 750 | 8586839 | 02fabfe80696df276f1b266fe88d6eac58aeaf545239d4dcad99d8f2207860a6 |
| a5f2ec22 | 800 | 8590520 | 4180bc6ff619655777753e0b3cf38238633223dcdbbf9106304608c3457aedda |
| a5f2ec22 | 880 | 8631018 | d243b536cd09e906869af6c29f3ce88b65a9eb6fa5eec4528b8557776616ee61 |
| 5a2f99aa | 640 | 8365331 | 5c21948b2a143c63101579a5f5e072f985ec89b265e5a1622c4cd4034b080f6c |
| 5a2f99aa | 720 | 8277453 | cae454dc5127b31b0794f6905de7ec7603843d5129d1fc3ca48029ed2be80d61 |
| 5a2f99aa | 750 | 8367302 | bc30cc6a670a733b560a284f07809a85950e2df80d4309e90be8302b86ad362f |
| 5a2f99aa | 800 | 8319132 | bc11e7fa1231460b5b086bb66bb5f1fded514fc5642d1226b4c3586286b47240 |
| 5a2f99aa | 880 | 8359542 | e5e91d1b8f750032726f55683aae922207579462eca8e7f21c316489069ec329 |
| 8f2e16c4 | 640 | 8307034 | 3f7a5674ae9b2cab30a9c3b39b6fe2a7d781d4dd4db1c38b73d96b5905d4816b |
| 8f2e16c4 | 720 | 8347109 | 60859fbe5c340ee68e76089ece8b900916894644d355fe2599db35a8992262fb |
| 8f2e16c4 | 750 | 8383238 | 0615c249998246584ea1041a64fca06d1c49db3fbeb237346d3cfe4af403da71 |
| 8f2e16c4 | 800 | 8327792 | 2b8a24f56f92611ecd0ce7d070398336cf7f63c50b90819a727790dbe526e373 |
| 8f2e16c4 | 880 | 8372432 | f7668aee53edbb45030cb256b09f6c934c87aef623deda6e37a647e559e4dbd2 |
| f142d2c6 | 640 | 8486271 | c8b578a27b28fca72fcbf1ef06f6876b4ffc58459bffe9d936de9511ef033a41 |
| f142d2c6 | 720 | 8774220 | c4d93099075ee6d0bb37b9dfdcbcc0508af82ec7d8327891eedeaba86d2c7c99 |
| f142d2c6 | 750 | 8491255 | 3f4f2a2524cf139dffb0e0e25d59cdcbd769c2b91655f3971a49ac8e6f56f803 |
| f142d2c6 | 800 | 8762129 | 56bfcb4d60577b404224f1801189745824011c500a170cf131d010f62a7c6304 |
| f142d2c6 | 880 | 8418619 | 1eb4eee494ef8a4203ac7e70d1189491b076105a63e0289a460fb8bfbbb3e0a7 |
| 22609d51 | 640 | 8409003 | e0acfd521f975cbd8bfdfc333f04c72c7c583857952fc32f1802fe26528b6fd1 |
| 22609d51 | 720 | 8465373 | 8328d95b5ee9aa0a3433c3b215f2211afa92642e36f88d9d4b63f9058e0a9897 |
| 22609d51 | 750 | 8484239 | 1af421e0d6fa63bcf43f6a7b268f672ff3cf0f25d31af1c4ab174b1ac20a722c |
| 22609d51 | 800 | 8472816 | 4eef45677090bf1e8720fea9434ae54b68f802158e6d5e39d125f3c7066d8f60 |
| 22609d51 | 880 | 8469878 | b8a6bf3da7fd6fdb29bf8595875e35baa548430de2845bd79ec0f9ff645ef950 |
| 6358854e | 640 | 8882271 | ec52996f0f4a4e3f8b8224d3eab9a5964f8a1cda1a3280b5fb43d875b2037a94 |
| 6358854e | 720 | 8831213 | bf40d218717c9ea56f2bb749464298ae57c9b102fc58cf86a546eedf25745775 |
| 6358854e | 750 | 8803621 | f973d280516fd2b8ec4133886c33c41bb5d4e4edb69881bf75588653ae4bb422 |
| 6358854e | 800 | 8808012 | 5a3af0cb675404cda8b424ba673e6955a383f690c7f2c91a65b820875fbf01d9 |
| 6358854e | 880 | 8707256 | cd2019a27d8c1607a3638b3b75dca880f4a58d1b5c0a2963bf98b5ca353a3fc1 |
| 24149f5c | 640 | 8781237 | 7717bced26bc6d99ea1b8bfe9946f333bd84e934a4c655157fdcef36cb29b910 |
| 24149f5c | 720 | 8735189 | c789f6e594bf113d2d48d511edba555dd55185dd22ec485d6f9c465b22863c6c |
| 24149f5c | 750 | 8910540 | 9fa971e45daf0896936d52abc7e520174d7803cf5d0385cbcc104a45b83e36b7 |
| 24149f5c | 800 | 8896702 | 444bfd8d4b87483c24afe2e46779e8ffeb58e7fbe7c4b1755fc77f68a737df16 |
| 24149f5c | 880 | 9066021 | ff2a501ef7c01dad6886b78d2644a7c8c3d56d24f280d60838a4bc7be8e82e19 |
| 8ac7e5d5 | 640 | 8304399 | 427f2359cfebdc5d8cc4ef90ff77b55ae9ab0c48f681c5b46629d48987de5b76 |
| 8ac7e5d5 | 720 | 8295740 | be30e1ca2e5a4b39fa0f16e92af1962ae664a42cc0ddd76a11319c185cb32497 |
| 8ac7e5d5 | 750 | 8255469 | b51ccf2ccb0c2cfd31dd05fe9df731daf6795694a3e369895465845fcdcb1550 |
| 8ac7e5d5 | 800 | 8241501 | 8f76d26e76737e0b7a38c007e2bd1bff868febfce3a8930aa4b97d182ba26761 |
| 8ac7e5d5 | 880 | 8304463 | 77c98347eab4cddcd88d4b003f6df0d90863fc0222e8d01eb79c6fced940327b |
| 6a22a5b4 | 640 | 8235525 | f35c56865b16fe7306c3ff78ddebf6a86f348f4052ff781b7cdd328a74941a20 |
| 6a22a5b4 | 720 | 8312969 | 9057c8fa49a05a1ccca177a5aec74dfb3c5d9697aabc4543470bf7d45b85dc30 |
| 6a22a5b4 | 750 | 8291590 | ae442a4dbe1dff533e8f9e2b50ed48115c52c2a7dd82cb4ee6b86279eebb25b6 |
| 6a22a5b4 | 800 | 8250924 | d115e702fef07fc19b21eef41cc786461fa9fcd2b8de1771157dbd66eae8a472 |
| 6a22a5b4 | 880 | 8264715 | 7912eab6ed223a92fd108f89df5541381d1dd1c8f6947e46df6bf18f37366d0d |
| 5bfcf68f | 640 | 8479572 | b8fe25def2f3fcdd3602692ae658afd3bfe919efb0584dfdbf8959a7d3d9dd6b |
| 5bfcf68f | 720 | 8478118 | 3a9ecbb3ee53155ab3f2d55f8c749bac686e9170eab34623eb636edc0b225b3c |
| 5bfcf68f | 750 | 8508715 | 1e686b580f647849efa40a631c79ac7280c57801b9212fd439fb09ceba8d5b2b |
| 5bfcf68f | 800 | 8529339 | 0a1959716ea004893154f5a03cd8bf5e2e957bcb919634c62647ef5646837fd0 |
| 5bfcf68f | 880 | 8503979 | 1b18823e94da6ee0fc5913a111f57a6dc4f150eec63ad375bd047a1385fdd026 |
| eb7e9f3f | 640 | 8183820 | a33e74b59f91a0f625ba2621ccbdc9f2d95db7d7e38cd332e99354988c0d8902 |
| eb7e9f3f | 720 | 8201053 | eaf9beccb86dd18a6600be830dc3aa719ae49d3a4835f521dc7cad7091390923 |
| eb7e9f3f | 750 | 8417575 | 2c5a96ce29a25dbf7a707e212def5d0acf62f2c4804caabb407ee8866d62937a |
| eb7e9f3f | 800 | 8221385 | 91facdce2321fdb69c737e2905a2c5a6bc58df40a91d1e1fffcb723a7b86f3b2 |
| eb7e9f3f | 880 | 8341916 | 11090beed255dc28f7ca0919de05d6720f7167992fe4b56b79f0b9ff825dcf00 |
| 68f5f1e4 | 640 | 8543652 | 5f2b0f48160fa7a162f2aa9cd82c5141ab3f35879fec5250da4d8c01fe4c10a8 |
| 68f5f1e4 | 720 | 8515449 | 128d5568ccd5be704ef75158438f7d0fc01da9efce6b4f7cb7294f3257c15a2e |
| 68f5f1e4 | 750 | 8556943 | 39afa70d8c13e94a16de67b94c3d858adc6d50e6ab53d6fc87590e369e3ccc82 |
| 68f5f1e4 | 800 | 8582555 | 7a27e7fc7629f3bb3847f57532cff27e153c5081e9d4747e8b49982882e497e8 |
| 68f5f1e4 | 880 | 8621775 | 5f73056611fbd5df089707958323a1bbeffdd4c2bcf99872b05601c45c6254ce |
| dab512bd | 640 | 9126045 | dfabc56c6a319a05390d8409bdf9869b3a1d03892c8219d26e8409f061465194 |
| dab512bd | 720 | 8980014 | cde1e852e8eaf04e476f8b44eca3a5267f4fdc98d68e07605cb1fa5222ca6e6a |
| dab512bd | 750 | 9128526 | beb231d045f9c0c3e0cb472b196fb105b9bc51b9e9503299e8de8a9ef4127570 |
| dab512bd | 800 | 9056677 | 5a34c2899a7ef44b89ff7418ffaec8ef1496b87711085fc1b61fd39f6de54e63 |
| dab512bd | 880 | 8952886 | b21d2ce4df29ecc13e73a32ff913ab7a33addb4af9b4116342b72eeda1daf995 |

Sync (timestamps) files: a6fe3779 3056 B, f211d54e 4848 B, 4431f9fd 3232 B, 07abb39b 2560 B, 00c425fd 4160 B, a5f2ec22 2832 B, 5a2f99aa 3040 B, 8f2e16c4 160 B, f142d2c6 160 B, 22609d51 3392 B, 6358854e 4800 B, 24149f5c 4176 B, 8ac7e5d5 4496 B, 6a22a5b4 2752 B, 5bfcf68f 3424 B, eb7e9f3f 5552 B, 68f5f1e4 4096 B, dab512bd 3088 B.
