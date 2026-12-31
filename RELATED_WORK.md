# Related work

The [Agentic Video Control Cookbook](README.md) puts existing methods together as examples your agent can run. This page lists 135 papers on the same idea: control a generator with conditions you can read. 102 of them train nothing for that control. 26 do, and they are listed separately. The other 7 are benchmarks and a previz system.

## Why "explicit"?

We call this family **training-free, explicit-condition generation**.

- **Training-free:** the generator stays frozen. The paper trains or fine-tunes nothing to add the control. Some use a control model that was already trained, as it is; they are marked †.
- **Explicit condition:** you steer with things a person can read, such as a path, a mask, a depth map or a rough draft.
- **The latent is fairly explicit too.** It is a matrix you can look at, and each position in it matches a patch of pixels. That is why moving, masking or repainting part of a latent does roughly the same to the picture.

[Latent Space Programming](https://latent-space-programming.github.io/) (LSP) adds a twist: an LLM writes code that edits the latent itself, looks at the result, and rewrites it.

## What our demos use

The demos run on MiniMax-H3 with frozen weights. Two ideas do most of the work:

- **[SDEdit](https://arxiv.org/abs/2108.01073)** ([@chenlin_meng](https://x.com/chenlin_meng/status/1422753979809685508)): add noise to a rough draft, then let the model repaint it.
- **[Time-to-Move](https://arxiv.org/abs/2511.08633)** ([@NoamRot](https://x.com/NoamRot/status/1988968967684419812), [@orlitany](https://x.com/orlitany/status/1988977173844418595)): use a different noise level for each region, so some parts follow the draft closely and others are free.

First-frame and last-frame conditions are built into H3. The opening dive uses only text and a last frame. The demos do not use attention steering, feature transport or latent refinement.

**Closest to our workflow:** [Code Video Model](https://code-video-model.github.io/) ([@guocheng_qian](https://x.com/guocheng_qian/status/2109445639323140401)). A coding agent writes a scene, renders a draft, and a frozen MiniMax-H3 follows it. It passes the draft to the model as a reference video, in the early steps only. We add noise to the draft and repaint it, with a noise level for each region.

## Each LSP operation and its relatives

| Operation | Earliest we found | Closest we found | Why it is close |
|---|---|---|---|
| Repaint a noised draft | [SDEdit](https://arxiv.org/abs/2108.01073), 2021-08 | [Time-to-Move](https://arxiv.org/abs/2511.08633), 2025-11 | video; a rough animation is the draft |
| Local denoising | [Blended Diffusion](https://arxiv.org/abs/2111.14818), 2021-11 | [Time-to-Move](https://arxiv.org/abs/2511.08633), 2025-11 | video; one noise level per region |
| Feature transport | [Plug-and-Play](https://arxiv.org/abs/2211.12572), 2022-11 | [VideoHandles](https://arxiv.org/abs/2503.01107), 2025-03 | video; lifts features to 3D and projects them back |
| Attention steering | [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626), 2022-08 | [eDiff-I](https://arxiv.org/abs/2211.01324), 2022-11 | image; adds a bias before the softmax. For video, see FreeTraj |
| Latent refinement | [DPS](https://arxiv.org/abs/2209.14687), 2022-09 | [ReSample](https://arxiv.org/abs/2307.08123), 2023-07 | image; optimizes the latent through the decoder. For video, see Frame Guidance |
| Motion planning | [LVD](https://arxiv.org/abs/2309.17444), 2023-09 | [InterPlay](https://arxiv.org/abs/2612.05419), 2026-12 | video; an agent plans, simulates, checks and corrects |
| Scene memory | [Text2Room](https://arxiv.org/abs/2303.11989), 2023-03 | [World in World](https://arxiv.org/abs/2609.11548), 2026-09 | video; the model reads earlier views as clean states |
| Sample reuse | [FreeInit](https://arxiv.org/abs/2312.07537), 2023-12 | [KeyID](https://arxiv.org/abs/2608.16154), 2026-08 | video; edits keyframes of a draft, then fills in between |
| An LLM writes the program | [CTG++](https://arxiv.org/abs/2306.06344), 2023-06 | [Code as Pixels](https://arxiv.org/abs/2612.17346), 2026-12 | image; an agent edits the picture during denoising |

The LSP paper is not out yet, so this follows its project page as of December 31, 2026. "Earliest" and "closest" mean among the papers we found. Corrections are welcome.

We did not find an earlier system where an LLM freely writes programs that edit a video model's features, noisy latents and attention, then rewrites them after seeing the result. That combination is what LSP brings.

## Training-free methods

"Author post" links to a post on X by one of the authors. A dash means we did not find one. † means the paper trains nothing itself, but uses an existing control model that was already trained, such as ControlNet or VACE.

### Drafts, warping and local repainting

**Image**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[SDEdit](https://arxiv.org/abs/2108.01073)**<br>Chenlin Meng et al., 2021-08 | rough sketch or image | adds noise to the draft, then denoises from there | [@chenlin_meng](https://x.com/chenlin_meng/status/1422753979809685508) |
| **[Blended Diffusion](https://arxiv.org/abs/2111.14818)**<br>Omri Avrahami et al., 2021-11 | mask, text | puts the noised original back outside the mask at every step; CLIP gradients inside | [@OmriAvr](https://x.com/OmriAvr/status/1499416629532405763) |
| **[RePaint](https://arxiv.org/abs/2201.09865)**<br>Andreas Lugmayr et al., 2022-01 | mask | puts the known area back at every step and resamples | – |
| **[Blended Latent Diffusion](https://arxiv.org/abs/2206.02779)**<br>Omri Avrahami et al., 2022-06 | mask, text | the same blending, done in latent space | [@OmriAvr](https://x.com/OmriAvr/status/1653758535660888066) |
| **[DiffEdit](https://arxiv.org/abs/2210.11427)**<br>Guillaume Couairon et al., 2022-10 | text (finds the mask itself) | inverts the image, then repaints inside the mask | – |
| **[MultiDiffusion](https://arxiv.org/abs/2302.08113)**<br>Omer Bar-Tal et al., 2023-02 | boxes or masks, each with text | fuses several denoising paths at every step | [@omerbartal](https://x.com/omerbartal/status/1626442844536819712) |
| **[RF-Inversion](https://arxiv.org/abs/2410.10792)**<br>Litu Rout et al., 2024-10 | source image, text | inverts to noise and steers the flow | [@litu_rout_](https://x.com/litu_rout_/status/1846046009668878799) |
| **[FlowEdit](https://arxiv.org/abs/2412.08629)**<br>Vladimir Kulikov et al., 2024-12 | source and target text | moves straight from source to target, no inversion | [@inbarhub](https://x.com/inbarhub/status/1867342346150412725) |

**Video**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[Text2Video-Zero](https://arxiv.org/abs/2303.13439)**<br>Levon Khachatryan et al., 2023-03 | motion direction | shifts the starting latents; cross-frame attention | [@humphrey_shi](https://x.com/humphrey_shi/status/1709380507878728135) |
| **[MotionCraft](https://arxiv.org/abs/2405.13557)**<br>Luca Savant Aira et al., 2024-05 | optical flow from a physics simulation | warps noisy latents along the flow | – |
| **[NVS-Solver](https://arxiv.org/abs/2405.15364)**<br>Meng You et al., 2024-05 | camera path, depth-warped views | adjusts the score during sampling | – |
| **[CamTrol](https://arxiv.org/abs/2406.10126)**<br>Chen Hou and Zhibo Chen, 2024-06 | camera path | rearranges noisy latents with a point cloud | – |
| **[PhysGen](https://arxiv.org/abs/2409.18964)**<br>Shaowei Liu et al., 2024-09 | force and torque | simulates a draft video, adds noise, then denoises | [@stevenpg8](https://x.com/stevenpg8/status/1840857643918713173) |
| **[ViewExtrapolator](https://arxiv.org/abs/2411.14208)**<br>Kunhao Liu et al., 2024-11 | 3D render | pulls denoising towards the render | [@SongNeverPanic](https://x.com/SongNeverPanic/status/1859887708765900825) |
| **[Latent-Reframe](https://arxiv.org/abs/2412.06029)**<br>Zhenghong Zhou et al., 2024-12 | camera path | rearranges latents with a point cloud, then fills the holes | – |
| **[Zero4D](https://arxiv.org/abs/2503.22622)**<br>Jangho Park et al., 2025-03 | camera path, depth-warped views | edits noisy latents on a camera-by-time grid | – |
| **[WorldForge](https://arxiv.org/abs/2509.15130)**<br>Chenxi Song et al., 2025-09 | camera path, warped video | corrects each prediction; fuses only the latent channels that carry motion | – |
| **[Time-to-Move](https://arxiv.org/abs/2511.08633)**<br>Assaf Singer et al., 2025-11 | rough animation, mask | a different noise level inside and outside the mask | [@NoamRot](https://x.com/NoamRot/status/1988968967684419812) |
| **[FreeOrbit4D](https://arxiv.org/abs/2601.18993)**<br>Wei Cao et al., 2026-01 | source video, new camera path | rebuilds the scene in 4D and renders depth along the new path, which an existing trained VACE turns into video † | [@vveicao](https://x.com/vveicao/status/2038843827906122170) |
| **[ProxyUp](https://arxiv.org/abs/2607.03732)**<br>Zanwei Zhou et al., 2026-07 | proxy video, text | inverts the proxy video, then adds noise by region | – |

### Attention and features

**Image**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[Prompt-to-Prompt](https://arxiv.org/abs/2208.01626)**<br>Amir Hertz et al., 2022-08 | edited text | swaps cross-attention maps | – |
| **[eDiff-I](https://arxiv.org/abs/2211.01324)**<br>Yogesh Balaji et al., 2022-11 | painted regions tied to words | adds a bias to cross-attention before the softmax (paint-with-words) | – |
| **[Plug-and-Play](https://arxiv.org/abs/2211.12572)**<br>Narek Tumanyan et al., 2022-11 | reference image | injects features and self-attention | – |
| **[Directed Diffusion](https://arxiv.org/abs/2302.13153)**<br>Wan-Duo Kurt Ma et al., 2023-02 | boxes | edits cross-attention in early steps | – |
| **[MasaCtrl](https://arxiv.org/abs/2304.08465)**<br>Mingdeng Cao et al., 2023-04 | reference image, text | takes self-attention keys and values from the reference | – |
| **[DenseDiffusion](https://arxiv.org/abs/2308.12964)**<br>Yunji Kim et al., 2023-08 | region text, layout | adjusts attention to follow the layout | – |
| **[Diffusion Handles](https://arxiv.org/abs/2312.02190)**<br>Karran Pandey et al., 2023-12 | 3D move of an object, depth | lifts activations to 3D, moves them, projects back | – |
| **[FreeControl](https://arxiv.org/abs/2312.07536)**<br>Sicheng Mo et al., 2023-12 | any structure image (depth, edges, mesh) | guides sampling with gradients in a feature subspace | [@zhoubolei](https://x.com/zhoubolei/status/1737916719925199043) |
| **[Ctrl-X](https://arxiv.org/abs/2406.07540)**<br>Kuan Heng Lin et al., 2024-06 | structure image, appearance image | injects features and self-attention, no gradients | [@kuanhenglin](https://x.com/kuanhenglin/status/1840929104545399040) |

**Video**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[FateZero](https://arxiv.org/abs/2303.09535)**<br>Chenyang Qi et al., 2023-03 | text | stores and blends attention maps | – |
| **[Rerender A Video](https://arxiv.org/abs/2306.07954)**<br>Shuai Yang et al., 2023-06 | source video, optical flow | cross-frame attention; warps and fuses latents † | [@ccloy](https://x.com/ccloy/status/1703317122942972003) |
| **[TokenFlow](https://arxiv.org/abs/2307.10373)**<br>Michal Geyer et al., 2023-07 | source video | moves features between matching points across frames | [@GeyerMichal](https://x.com/GeyerMichal/status/1682831560544845826) |
| **[FLATTEN](https://arxiv.org/abs/2310.05922)**<br>Yuren Cong et al., 2023-10 | optical flow | runs attention along flow paths | – |
| **[Peekaboo](https://arxiv.org/abs/2312.07509)**<br>Yash Jain et al., 2023-12 | box or mask per frame | masks spatial and temporal attention | – |
| **[TrailBlazer](https://arxiv.org/abs/2401.00896)**<br>Wan-Duo Kurt Ma et al., 2023-12 | boxes at keyframes | edits spatial and temporal attention in early steps | [@KurtMa4](https://x.com/KurtMa4/status/1742671557816918377) |
| **[FRESCO](https://arxiv.org/abs/2403.12962)**<br>Shuai Yang et al., 2024-03 | matches within and across frames | optimizes features and guides attention † | [@liuziwei7](https://x.com/liuziwei7/status/1771203986298671400) |
| **[MotionMaster](https://arxiv.org/abs/2404.15789)**<br>Teng Hu et al., 2024-04 | camera motion of a reference video | swaps temporal attention maps | – |
| **[FreeTraj](https://arxiv.org/abs/2406.16863)**<br>Haonan Qiu et al., 2024-06 | box path | edits starting noise and attention | [@qhnmoon](https://x.com/qhnmoon/status/1810896138905727036) |
| **[DiTCtrl](https://arxiv.org/abs/2412.18597)**<br>Minghong Cai et al., 2024-12 | several prompts in sequence | shares keys and values in a diffusion transformer | [@yshan2u](https://x.com/yshan2u/status/1871941000232652875) |
| **[VideoGrain](https://arxiv.org/abs/2502.17258)**<br>Xiangpeng Yang et al., 2025-02 | region text | adjusts space-time attention | – |
| **[VideoHandles](https://arxiv.org/abs/2503.01107)**<br>Juil Koo et al., 2025-03 | 3D position of an object | lifts features to a shared 3D scene, edits it, projects back to each frame | [@juilkoo](https://x.com/juilkoo/status/1897553857481220116) |
| **[RoPECraft](https://arxiv.org/abs/2505.13344)**<br>Ahmet Berke Gokmen et al., 2025-05 | optical flow of a reference video | warps the rotary position encoding, then optimizes it briefly | – |
| **[DiTraj](https://arxiv.org/abs/2509.21839)**<br>Cheng Lei et al., 2025-09 | box path | edits 3D position encoding; separate guidance for foreground and background | – |
| **[QWERTY](https://arxiv.org/abs/2607.01869)**<br>Kyobin Choo et al., 2026-07 | dragged objects, optical flow | warps the queries of a diffusion transformer | – |

### Gradient guidance and latent optimization

**Image**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[DPS](https://arxiv.org/abs/2209.14687)**<br>Hyungjin Chung et al., 2022-09 | a degraded observation | gradient of the measurement error during sampling | [@hyungjin_chung](https://x.com/hyungjin_chung/status/1616676846006935553) |
| **[Attend-and-Excite](https://arxiv.org/abs/2301.13826)**<br>Hila Chefer et al., 2023-01 | words in the prompt | updates latents with an attention loss | [@hila_chefer](https://x.com/hila_chefer/status/1653413233858867201) |
| **[Universal Guidance](https://arxiv.org/abs/2302.07121)**<br>Arpit Bansal et al., 2023-02 | any differentiable function | gradient during sampling | [@arpitbansal297](https://x.com/arpitbansal297/status/1627688461237907458) |
| **[FreeDoM](https://arxiv.org/abs/2303.09833)**<br>Jiwen Yu et al., 2023-03 | any differentiable energy | gradient during sampling | – |
| **[DOODL](https://arxiv.org/abs/2303.13703)**<br>Bram Wallace et al., 2023-03 | classifier and other losses | optimizes the starting noise | – |
| **[Layout Guidance](https://arxiv.org/abs/2304.03373)**<br>Minghao Chen et al., 2023-04 | boxes | updates latents with an attention loss | – |
| **[Self-Guidance](https://arxiv.org/abs/2306.00986)**<br>Dave Epstein et al., 2023-06 | object position, size, look | gradients on attention and activations | [@holynski_](https://x.com/holynski_/status/1664685280723337244) |
| **[ReSample](https://arxiv.org/abs/2307.08123)**<br>Bowen Song et al., 2023-07 | a degraded observation | optimizes the clean latent through the frozen decoder | – |
| **[BoxDiff](https://arxiv.org/abs/2307.10816)**<br>Jinheng Xie et al., 2023-07 | boxes | updates latents with an attention loss | – |
| **[TFG](https://arxiv.org/abs/2409.15761)**<br>Haotian Ye et al., 2024-09 | any target | one framework for several guidance methods | [@haotian_yeee](https://x.com/haotian_yeee/status/1859672842658512908) |

**Video**

| Paper | You give | How it works | Author post |
|---|---|---|---|
| **[Space-Time Features](https://arxiv.org/abs/2311.17009)**<br>Danah Yatim et al., 2023-11 | motion of a reference video | optimizes latents with a space-time feature loss | [@DanahYatim](https://x.com/DanahYatim/status/1729909785418465335) |
| **[Motion-Zero](https://arxiv.org/abs/2401.10150)**<br>Changgu Chen et al., 2024-01 | box path | starting noise, attention loss, temporal attention | – |
| **[MOFT](https://arxiv.org/abs/2405.14864)**<br>Zeqi Xiao et al., 2024-05 | reference motion or a direction | guides sampling with motion features | – |
| **[MotionClone](https://arxiv.org/abs/2406.05338)**<br>Pengyang Ling et al., 2024-06 | reference video | guides sampling with temporal attention | – |
| **[SG-I2V](https://arxiv.org/abs/2411.04989)**<br>Koichi Namekata et al., 2024-11 | box path | optimizes latents so features line up along the path | [@Koichi_N_](https://x.com/Koichi_N_/status/1854951728044818693) |
| **[DiTFlow](https://arxiv.org/abs/2412.07776)**<br>Alexander Pondaven et al., 2024-12 | reference video | optimizes latents or position encoding to match motion read from attention | [@alexpondaven](https://x.com/alexpondaven/status/1866753456088002590) |
| **[Frame Guidance](https://arxiv.org/abs/2506.07177)**<br>Sangwon Jang et al., 2025-06 | keyframes, depth, sketch, style | decodes chosen frames, computes a loss, updates the latents | [@jangsangwon7](https://x.com/jangsangwon7/status/1932791807663910958) |

### An LLM or agent sets the conditions

| Paper | Output | The LLM decides | How it reaches the generator | Looks and revises | Author post |
|---|---|---|---|---|---|
| **[LMD](https://arxiv.org/abs/2305.13655)**<br>Long Lian et al., 2023-05 | image | boxes with text | attention control and latent composition | no | – |
| **[LayoutGPT](https://arxiv.org/abs/2305.15393)**<br>Weixi Feng et al., 2023-05 | image | boxes | an existing trained GLIGEN reads the boxes † | no | – |
| **[CTG++](https://arxiv.org/abs/2306.06344)**<br>Ziyuan Zhong et al., 2023-06 | traffic paths | **loss functions, as code** | gradient during diffusion sampling | no | [@Ziyuan_Zhong_](https://x.com/Ziyuan_Zhong_/status/1670496112325664768) |
| **[LVD](https://arxiv.org/abs/2309.17444)**<br>Long Lian et al., 2023-09 | video | boxes per frame | updates latents with an attention energy | no | – |
| **[FlowZero](https://arxiv.org/abs/2311.15813)**<br>Yu Lu et al., 2023-11 | video | boxes per frame, background motion | starting noise and region guidance | checks the layout only | – |
| **[SLD](https://arxiv.org/abs/2311.16090)**<br>Tsung-Han Wu et al., 2023-11 | image | add, remove, move, change | latent composition | **yes**, several rounds | [@Boyiliee](https://x.com/Boyiliee/status/1765928403188977708) |
| **[RPG](https://arxiv.org/abs/2401.11708)**<br>Ling Yang et al., 2024-01 | image | regions with text | regional diffusion | optional | – |
| **[GenArtist](https://arxiv.org/abs/2407.05600)**<br>Zhenyu Wang et al., 2024-07 | image | task steps, tools, positions | calls existing models, some of them trained for control † | **yes** | [@XihuiLiu](https://x.com/XihuiLiu/status/1840031232983433241) |
| **[GenMAC](https://arxiv.org/abs/2412.04440)**<br>Kaiyi Huang et al., 2024-12 | video | boxes per frame, prompts, guidance strength | attention guidance, as in LVD | **yes**, several rounds | [@XihuiLiu](https://x.com/XihuiLiu/status/1866146800123720109) |
| **[Video-MSG](https://arxiv.org/abs/2504.08641)**<br>Jialu Li et al., 2025-04 | video | layout and paths for a draft video, and how much noise to add | adds noise to the draft, then denoises | no | [@shoubin621](https://x.com/shoubin621/status/1911878244518993996) |
| **[DyST-XL](https://arxiv.org/abs/2504.15032)**<br>Weijie He et al., 2025-04 | video | keyframe layouts | layout masks on attention | no | – |
| **[MOVi](https://arxiv.org/abs/2505.22980)**<br>Aimon Rahman et al., 2025-05 | video | object paths | rearranges starting noise, edits attention | no | – |
| **[SketchVerify](https://arxiv.org/abs/2511.17450)**<br>Yidong Huang et al., 2025-11 | video | object paths | an existing trained video model reads the paths (ATI) † | checks the paths on a sketch video first | [@hanlin_hl](https://x.com/hanlin_hl/status/1993028099500654819) |
| **[PhyRPR](https://arxiv.org/abs/2601.09255)**<br>Yibo Zhao et al., 2026-01 | video | physical states, keyframes, coarse motion | fuses the coarse motion into noisy latents | checks keyframes only | – |
| **[AFS-Search](https://arxiv.org/abs/2603.18627)**<br>Ping Chen et al., 2026-03 | image | what is wrong and where | steers the flow in that region | **yes**, during denoising | – |
| **[CausalMotion](https://arxiv.org/abs/2606.14317)**<br>Sihan Zhuang et al., 2026-06 | video | keyframes, object paths | soft guidance during sampling | no | – |
| **[MLLM-SC](https://arxiv.org/abs/2608.16513)**<br>Junhao Chen et al., 2026-08 | video | corrective prompts | re-noises midway and continues with the new prompt | **yes**, during denoising | – |
| **[Fluid-Gen-Zero](https://arxiv.org/abs/2610.10984)**<br>Hong Huang et al., 2026-10 | video | how to split the clip (a simulator computes the fluid) | puts the simulation into the latents by region | no | – |
| **[PSC-Gen](https://arxiv.org/abs/2611.28756)**<br>Wonsik Shin et al., 2026-11 | video | physical states and keyframes | fills in between keyframes, then injects only the low frequencies | checks keyframes only | – |
| **[InterPlay](https://arxiv.org/abs/2612.05419)**<br>León Begiristain and Adam Kortylewski, 2026-12 | video | what to simulate, physical properties | early steps follow the simulation, later steps run free | **yes**, on the reconstruction and simulation | [@AdamKortylewski](https://x.com/AdamKortylewski/status/2129901380584472980) |
| **[Code as Pixels](https://arxiv.org/abs/2612.17346)**<br>Hongyang Du et al., 2026-12 | image | **Python programs** | decodes, edits pixels, encodes again, repaints what changed | **yes**, during denoising | – |

In CTG++, the traffic diffusion model is trained by the authors. The training-free part is the guidance that the LLM writes.

### An agent writes code, a frozen video model follows the draft

| Paper | What the agent makes | How the draft reaches the video model | Looks and revises | Author post |
|---|---|---|---|---|
| **[GPT4Motion](https://arxiv.org/abs/2311.12631)**<br>Jiaxi Lv et al., 2023-11 | Blender scripts, written by GPT-4 | depth and edges, read by two existing trained ControlNets † | no | – |
| **[World Narrative Model](https://arxiv.org/abs/2606.31946)**<br>Ye Chen et al., 2026-06 | agents build a 3D scene with motion and camera | gives plain renders to an existing video model; a light adapter is optional | **yes**, on the scene | – |
| **[Code Video Model](https://code-video-model.github.io/)**<br>Zhiyang Liang et al., 2026-10 | a Three.js program, rendered as a proxy video and a reference image | shows the proxy only in the first 25% of the denoising steps | **yes**, on the draft | [@guocheng_qian](https://x.com/guocheng_qian/status/2109445639323140401) |
| **[State World Models](https://arxiv.org/abs/2610.26811)**<br>Chan Yan Ki et al., 2026-10 | a program runs the rules and keeps the state; an editable 3D scene gives a preview | preview clip as a reference, plus an instruction | **yes**, updates the state from each clip | – |
| **[Coda-DaVinci](https://arxiv.org/abs/2611.26595)**<br>Yiyan Ji et al., 2026-11 | Blender scenes, with detail chosen for each task | draft as a reference, with a prompt written to match it | **yes**, inspects and repairs | – |
| **[Navigation Code World Model](https://arxiv.org/abs/2611.41729)**<br>Hongjin Chen et al., 2026-11 | a Three.js scene and a planned route | shows the draft only in early steps, following Code Video Model | **yes**, on the scene | – |
| **[PhysVideo](https://arxiv.org/abs/2612.03471)**<br>Xin Li et al., 2026-12 | a scene program, then simulated | conditions on the simulation | **yes**, measures the motion in the video, then fixes the program or renders again | – |
| **[Film World Model](https://arxiv.org/abs/2612.24488)**<br>Jialong Zuo et al., 2026-12 | an LLM turns a novel into story states, run in Blender | draft for structure and motion; images and text for appearance | not found | – |
| **[Agentic Articulated Motion](https://arxiv.org/abs/2612.25288)**<br>Maxwell Jones et al., 2026-12 | a Blender program for the scene and moving parts | render plus a scene reference; fine-tuning is optional | **yes**, on the draft | [@maxwell54650346](https://x.com/maxwell54650346/status/2133658490304417935) |
| **[WorldMax](https://arxiv.org/abs/2612.25832)**<br>Renhua Ding et al., 2026-12 | one persistent Three.js world for a long video | draft, reference images and text each carry part of the plan | **yes**, on the world and draft | – |
| **[World Before Pixels](https://arxiv.org/abs/2612.37228)**<br>Ziyi Liu et al., 2026-12 | a scene to simulate | depth and contours, read by an existing trained VACE † | **yes**, on the simulation | – |
| **[Reelvolve](https://arxiv.org/abs/2612.45391)**<br>Merrick Lei et al., 2026-12 | 3D programs, and changes to its own workflow | draft as a reference | **yes**, on the video, and keeps what it learned | – |
| **[Evo4D](https://arxiv.org/abs/2612.45392)**<br>Shangzhe Di et al., 2026-12 | a Blender scene that keeps moving off screen | gives the draft to an existing video model | **yes**, a second agent checks the scene | – |

Code as Memory, in the next table, also works this way.

### Scene memory and sample reuse

| Paper | Output | How it works | LSP operation | Author post |
|---|---|---|---|---|
| **[Text2Room](https://arxiv.org/abs/2303.11989)**<br>Lukas Höllein et al., 2023-03 | 3D scene | keeps past views in a mesh, renders the next view, fills the holes | scene memory | [@LukasHollein](https://x.com/LukasHollein/status/1709673344310673613) |
| **[FreeInit](https://arxiv.org/abs/2312.07537)**<br>Tianxing Wu et al., 2023-12 | video | adds noise to its own output, keeps the low frequencies, generates again | sample reuse | [@_tianxing](https://x.com/_tianxing/status/1734790881482567981) |
| **[KeyID](https://arxiv.org/abs/2608.16154)**<br>Jianjie Luo et al., 2026-08 | video | makes a draft video, edits keyframes, fills in between | sample reuse | – |
| **[World in World](https://arxiv.org/abs/2609.11548)**<br>Chenxi Song et al., 2026-09 | video | self-attention reads earlier views as clean visual states | scene memory | – |
| **[Just Add Noise](https://arxiv.org/abs/2612.11776)**<br>Emile Anand et al., 2026-11 | image, video, text, robots | adds noise to an existing sample and continues under a new condition | sample reuse | – |
| **[WorldRehearsal](https://arxiv.org/abs/2612.13168)**<br>Yangbo Bian et al., 2026-12 | video | an agent keeps a 3D world and past views, and turns them into reference video and prompts | scene memory | – |
| **[Code as Memory](https://arxiv.org/abs/2612.36366)**<br>Xinyi Chen et al., 2026-12 | video | a coding agent keeps the scene as code; its render guides a frozen model, and new content is written back to the code | scene memory | – |

## Methods that train for the control

These also use explicit conditions, but the authors trained or fine-tuned a model to get the control. Papers that only use an existing trained control model are above, marked †.

### An LLM plans, a trained model renders

| Paper | Output | The LLM decides | Rendered by | Author post |
|---|---|---|---|---|
| **[VideoDirectorGPT](https://arxiv.org/abs/2309.15091)**<br>Han Lin et al., 2023-09 | video | boxes for several scenes | Layout2Vid | [@hanlin_hl](https://x.com/hanlin_hl/status/1707077045354930362) |
| **[VideoCoCo](https://arxiv.org/abs/2607.27380)**<br>Haodong Li et al., 2026-07 | video | **Blender code** | a fine-tuned video editor (an untuned version is also reported) | – |
| **[Code World Model](https://arxiv.org/abs/2608.25927)**<br>Yiwen Chen et al., 2026-08 | video | **code that keeps the world state**, compiled into a proxy video | a fine-tuned MiniMax-H3 | [@NTU_chenyiwen](https://x.com/NTU_chenyiwen/status/2092806735484625331) |
| **[Programmable World Model](https://arxiv.org/abs/2609.10540)**<br>Zheng-Hui Huang et al., 2026-09 | video | **programs for rules and states**, compiled into 3D boxes | a renderer trained on such boxes | [@alayastd](https://x.com/alayastd/status/2097610481469190317) |
| **[CodeV](https://arxiv.org/abs/2612.07890)**<br>Longbin Ji et al., 2026-12 | video | **code for a 3D proxy video**, checked and fixed by agents | a fine-tuned MiniMax-H3 | – |
| **[Program2Video](https://arxiv.org/abs/2612.13678)**<br>Niladri Shekhar Dutt et al., 2026-12 | video | **programs in a small language made for video** | a video model fine-tuned with LoRA | [@niladridutt](https://x.com/niladridutt/status/2131072284664406185) |
| **[AuraWorld](https://arxiv.org/abs/2612.26709)**<br>Yaqi Zhao et al., 2026-12 | video | **a 3D world in code**, rendered as proxy videos | an adapter trained for each world | [@raywzy1](https://x.com/raywzy1/status/2134134626247712861) |
| **[Video Editing as Coding](https://arxiv.org/abs/2612.39604)**<br>Zhengxuan Wei et al., 2026-12 | edited video | **edits to a Blender scene program**, revised after seeing the video | SolarRenderer, which is MiniMax-H3 with a trained control adapter | – |
| **[CodeVFX](https://arxiv.org/abs/2612.44984)**<br>Yuxuan Zhang et al., 2026-12 | visual effects | **a Three.js proxy animation** | a MiniMax-H3 fine-tuned with LoRA | – |

### The agent is trained, the video model stays frozen

| Paper | What is trained | How | Author post |
|---|---|---|---|
| **[Video-Coder](https://arxiv.org/abs/2611.09894)**<br>Chaoyang Wang et al., 2026-11 | a 9B agent that writes Blender code | supervised fine-tuning, then reinforcement learning | [@chaoyang735](https://x.com/chaoyang735/status/2119841354863833542) |
| **[VideoRSI](https://arxiv.org/abs/2611.38151)**<br>Cheng Chen et al., 2026-11 | a 27B agent that writes 3D scene programs | fine-tuning on programs that passed checks | – |
| **[CineCoder](https://arxiv.org/abs/2611.39699)**<br>Zexuan Yan et al., 2026-11 | a 27B agent that writes Three.js for several shots | supervised fine-tuning, then reinforcement learning | – |
| **[DominoPlanner](https://arxiv.org/abs/2612.02403)**<br>Jinfa Huang et al., 2026-12 | a planner that calls code tools for physical events | supervised fine-tuning, then reinforcement learning | – |

### Trained control

| Paper | Output | You give | Author post |
|---|---|---|---|
| **[GLIGEN](https://arxiv.org/abs/2301.07093)**<br>Yuheng Li et al., 2023-01 | image | boxes, keypoints | – |
| **[Gen-1](https://arxiv.org/abs/2302.03011)**<br>Patrick Esser et al., 2023-02 | video | depth | – |
| **[ControlNet](https://arxiv.org/abs/2302.05543)**<br>Lvmin Zhang et al., 2023-02 | image | edges, depth, pose | – |
| **[T2I-Adapter](https://arxiv.org/abs/2302.08453)**<br>Chong Mou et al., 2023-02 | image | sketch, depth, color | – |
| **[VideoComposer](https://arxiv.org/abs/2306.02018)**<br>Xiang Wang et al., 2023-06 | video | motion vectors, depth, sketch | – |
| **[SparseCtrl](https://arxiv.org/abs/2311.16933)**<br>Yuwei Guo et al., 2023-11 | video | sketch, depth or RGB for a few frames | – |
| **[MotionCtrl](https://arxiv.org/abs/2312.03641)**<br>Zhouxia Wang et al., 2023-12 | video | camera poses, object paths | [@xinntao](https://x.com/xinntao/status/1732674192490070518) |
| **[CameraCtrl](https://arxiv.org/abs/2404.02101)**<br>Hao He et al., 2024-04 | video | camera poses | – |
| **[Motion Prompting](https://arxiv.org/abs/2412.02700)**<br>Daniel Geng et al., 2024-12 | video | point tracks | [@dangengdg](https://x.com/dangengdg/status/1864145151322394922) |
| **[Diffusion as Shader](https://arxiv.org/abs/2501.03847)**<br>Zekai Gu et al., 2025-01 | video | 3D tracking video | [@YuanLiu41955461](https://x.com/YuanLiu41955461/status/1876992624864997730) |
| **[Go-with-the-Flow](https://arxiv.org/abs/2501.08331)**<br>Ryan Burgert et al., 2025-01 | video | noise warped along optical flow | [@realNingYu](https://x.com/realNingYu/status/1905710988843983162) |
| **[VACE](https://arxiv.org/abs/2503.07598)**<br>Zeyinzi Jiang et al., 2025-03 | video | depth, pose, mask, reference images | – |
| **[4Director](https://arxiv.org/abs/2610.02160)**<br>Wei Cao et al., 2026-10 | video | image, 3D paths for the camera and each object (rendered as depth for a trained adapter) | [@vveicao](https://x.com/vveicao/status/2105855449421758690) |

## Benchmarks and previz systems

| Paper | Type | What it does | Author post |
|---|---|---|---|
| **[Mind-of-Director](https://arxiv.org/abs/2603.14790)**<br>Shufeng Nan et al., 2026-03 | previz system | agents write the script, build the scene, block the characters and plan the camera in Unity. The output is the previz itself; no video model is used | – |
| **[WorldDraft](https://arxiv.org/abs/2611.16217)**<br>Zhiyu Hou et al., 2026-11 | benchmark | can a video model keep the motion of a coded draft and still change its look? | – |
| **[ProxyGenBench](https://arxiv.org/abs/2611.34457)**<br>Zhenchen Tang et al., 2026-11 | benchmark | how well video models follow drafts as draft detail, text and references vary | – |
| **[ClayBench](https://arxiv.org/abs/2611.40848)**<br>Hohin Kwan et al., 2026-11 | benchmark | scores the coded draft and the final video separately, to see where errors start | – |
| **[PrevisWorld](https://arxiv.org/abs/2612.02018)**<br>Chenxing Jiang et al., 2026-12 | benchmark | agents write Blender scenes whose renders guide a video model; 205 tasks, three levels of draft detail | – |
| **[RetakeBench](https://arxiv.org/abs/2612.41441)**<br>Wei Cao et al., 2026-12 | benchmark | real videos filmed again from extreme angles: does the camera follow the path, and does the subject stay intact? 83 cases, seven models | [@vveicao](https://x.com/vveicao/status/2136324829502734387) |
| **[CodeWorld-Bench](https://arxiv.org/abs/2612.45348)**<br>Yunqiao Yang et al., 2026-12 | benchmark | tests the whole path from scene program to final video | – |

For a wider list that includes trained renderers, see [Awesome Generative Renderers](https://github.com/GenRender-Hub/Awesome-Generative-Renderers).

## Notes

- Dates are the first arXiv version. We found no arXiv version of Code Video Model, so its date is that of the announcement.
- Depth can be used both ways. A depth ControlNet is trained. FreeControl and Frame Guidance follow depth without training.
- eDiff-I trains its own base model. Only its paint-with-words step is training-free.
- Text2Video-Zero, FateZero, TokenFlow and some other video methods run on an image model.
