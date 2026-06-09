# Generator architecture (faithful to Fig. 4, Xu et al.)

Transcribed block-by-block from Fig. 4. Input 256x256 normalised depth.

## Encoder
Downsample convs are channel-PRESERVING; the channel doubling happens in the first
ResBlock of each new stage (per Fig. 4).
| stage | op | out HxW | out C |
|---|---|---|---|
| stem | Conv2D(in_ch,32) | 256 | 32 |  (in_ch=1 paper; 3 with intensity+returns)
| e1a,e1b | ResBlock x2 (32,32) | 256 | 32 |  -> skip s1
| d1 | Conv2D stride2 (32,32, preserve) | 128 | 32 |
| e2a,e2b | ResBlock(32->64), ResBlock(64,64) | 128 | 64 |  -> skip s2
| d2 | Conv2D stride2 (64,64, preserve) | 64 | 64 |
| e3a,e3b | ResBlock(64->128), ResBlock(128,128) | 64 | 128 | -> skip s3
| d3 | Conv2D stride2 (128,128, preserve) | 32 | 128 |
| e4a | ResBlock(128->256) | 32 | 256 |
| attn | **Attention** | 32 | 256 |  (LayerNorm->QKV->softmax->@V->+res)
| e4b | ResBlock(256,256) | 32 | 256 | -> skip s4
| d4 | Conv2D stride2 (256,256, preserve) | 16 | 256 |
| e5a,e5b,e5c | ResBlock(256->512), ResBlock x2 (512,512) | 16 | 512 |
| esia1 | **ESIA #1** | 16 | 512 | -> Yc1 (1/16)
| cmid | Conv2D(512,256) | 16 | 256 |

## Decoder (bilinear up x2 + U-Net skip concat)
| stage | op | out HxW | out C |
|---|---|---|---|
| up + cat s4 | r1 ResBlock(512->256) | 32 | 256 |  (Fig.4 draws 768; inconsistent with the Conv2D 512,256 above, so we use 512=up256+skip256)
| r1b | ResBlock | 32 | 256 |
| esia2 | **ESIA #2** | 32 | 256 | -> Yc2 (1/8)
| c2 | Conv2D | 32 | 128 |
| up + cat s3 | r2 ResBlock(256->128) | 64 | 128 |
| r2b, c3 | ResBlock, Conv2D | 64 | 64 |
| up + cat s2 | r3 ResBlock(128->64) | 128 | 64 |
| r3b, c4 | ResBlock, Conv2D | 128 | 32 |
| up + cat s1 | r4 ResBlock(64->32) | 256 | 32 | -> feat (theta head)
| r4b | ResBlock | 256 | 32 |
| head | Conv2D(32,1) + tanh | 256 | 1 | -> Y

## Losses (Eq. 6-8)
- rec = CL(Yc1,GTc1) + CL(Yc2,GTc2) + CL(Y,GT)   [3-scale Charbonnier]
- adv = hinge (Eq.7);  lambda = ||grad rec|| / (||grad adv|| + 1e-6) clamp[0,3.5] (Eq.8)
- final L = rec + lambda*adv

## Faithful details inherited from cited refs
- Weight init Normal(0,0.02) (pix2pix [49]); Adam beta1=0.5 (pix2pix [49])
- Discriminator delay (VQGAN [48])
- lr 1e-4 cosine->1e-5, 300 ep, batch 8 (paper)


## Deviations wired into this generator
- `in_ch` is configurable. Paper input is 1-channel depth (Fig.4 stem Conv2D(1,32)). With `generator_radiometry: true` the input is 3-channel [depth, intensity, multi-return-fraction] and the stem becomes Conv2D(3,32). Everything else is unchanged.
- ESIA's coarse-DEM term Y_coarse = AttnScore.X_resized (Eq.4) is an ELEVATION, so the generator passes ESIA the **depth channel only** (`depth[:, :1]`), even when extra input channels are present.
