# Reading notes

What each paper says and what this project takes from it. The last column says how much of the paper each note is based on. Nobody's method is used without credit.

## Key papers

| Paper | Main point | What we use | Note based on |
|---|---|---|---|
| [Siewerdsen and Jaffray 2001](https://doi.org/10.1118/1.1339879) | Measured scatter in CBCT. The scatter-to-primary ratio (SPR) passed 100% for a pelvis-sized object. At that level voxel values were more than 30% too low, with nearly 20% cupping. | Definition of cupping (their Eq. 2b); the formula for how SPR lowers the measured attenuation (Eq. 3b) | Full text |
| [Rührnschopf and Klingenbeck 2011, Part 1](https://doi.org/10.1118/1.3599033) | Review of correction methods. Scatter estimation and scatter removal are separate steps. Perfect removal restores contrast but raises noise by the same factor (1 + SPR), so it does not improve the signal-to-noise ratio of a small detail. | Vocabulary; advice to estimate scatter on a coarse grid; what to expect for CNR in Stage 6 | Sections read: introduction, air gap, structure of correction methods, projection-based removal, error analysis, synopsis, kernel appendix. Not read: iterative and statistical methods. An [erratum](https://doi.org/10.1118/1.3633894) exists; its page would not open. |
| [Bootsma 2013](https://doi.org/10.1118/1.4822484) | Fourier analysis of simulated scatter. Sampling every 5 cm and 25 degrees was enough; 15 projections worked after low-pass filtering. | Support for the Stage 3 shortcut | 11 of 16 text passages (Wiley): abstract, introduction, methods, discussion, conclusions and part of the results |
| [Sun and Star-Lack 2010](https://doi.org/10.1088/0031-9155/55/22/007) | Adaptive scatter kernels (fASKS). Pelvis error fell from -90 to 19 HU. | Background for Stage 4; we do not copy this method | Abstract only |
| [Wang 2018](https://doi.org/10.1002/mp.12849) | Physics-based scatter correction for TrueBeam. Peak error in a 40 cm phantom: 217 HU uncorrected, 51 HU kernel, 17 HU theirs. They settled on 48 scatter angles for patients on a couch. For head scans the kernel method already did well. | 5 HU (root-mean-square) mark for a harmless error; upper limit of 0.9 on the scatter fraction | Full text |
| [Nomura 2019](https://doi.org/10.1002/mp.13583) | Network trained on GATE scatter from five simple phantoms. Head error 17.9 HU, against 21.8 HU for a kernel method. | **Closest earlier work.** Our Stage 5 is a smaller version of this idea. | Full text, through an automatic summary |
| [Maier 2019](https://doi.org/10.1002/mp.13274) | Deep scatter estimation (DSE). 28 head volumes were made from 7 patients by geometric transforms; 22 trained the network and 6 tested it. The text does not say whether copies of one patient were kept together. Log-type input worked better than raw intensity. A network trained without noise did poorly on noisy data. | A stricter split (all copies of a phantom stay in one group); log input; noisy training data; the simple kernel form for Stage 4 (from Ohnesorge 1999, see below) | Full text, as passages (Wiley); equations were missing |
| [Bayat 2023](https://doi.org/10.1002/mp.16681) | A complete CBCT pipeline: a tungsten 2D grid blocks most scatter and also measures what is left. Mean error 17 HU, against 38 HU for clinical CBCT. | HU non-uniformity metric (their Eq. 10); titanium filter; the reminder that beam hardening and lag also matter. Also a warning for our phantom size: differences between methods were small in 20 cm phantoms and much larger in body-sized phantoms with bone. | Full text |

## Added in Stage 5

- [Ronneberger 2015](https://doi.org/10.1007/978-3-319-24574-4_28): the U-Net, the type of network used here. Cited for credit, not read.
- [Arsenault 2025](https://doi.org/10.1002/acm2.70060): settings of the TrueBeam imaging protocols. Only table 1 was read. We use the thorax setting, 125 kVp and 270 mAs per scan.

## The Stage 4 kernel: where it comes from

- [Ohnesorge 1999](https://doi.org/10.1007/s003300050710) is the paper to cite. It was not read in full: the publisher's page would not open, OpenAlex lists no free copy, and a web search found none. We saw only the abstract text in the search result.
- The same first author's patent, [US 5,666,391](https://patents.google.com/patent/US5666391), is public and describes the calculation (read through an automatic summary). The scatter made along each ray is taken as proportional to I x (-ln(I/I0)), where I is the measured intensity. That is then blurred with a wide kernel and subtracted. This matches the description in Maier 2019.

## Geometry and tools

- Geometry: [Eldib, Bayat, Miften, Altunbas 2023](https://doi.org/10.1088/2057-1976/acfb8a) (methods read) and [Yan 2012](https://doi.org/10.1088/0031-9155/57/7/2063) (geometry passage only).
- Reconstruction: [Feldkamp 1984](https://doi.org/10.1364/JOSAA.1.000612) for FDK; [Rit 2014](https://doi.org/10.1088/1742-6596/489/1/012079) for RTK. Cited for credit, not read.
- Simulation: [Sarrut 2026](https://doi.org/10.1088/1361-6560/ae237b) for GATE 10. Spectrum: [Poludniowski 2021](https://doi.org/10.1002/mp.14945) for SpekPy. Abstracts read.

## Software and hardware corrections

Bayat 2023 reduces scatter with **hardware**: a grid in front of the detector, which also measures the scatter that is left. This project tests **software** corrections only, in simulation and without a grid. The two approaches complement each other.

## Also worth knowing

- [Cruz-Bastida 2024](https://doi.org/10.1117/1.jmi.11.2.024006) (abstract read): another simulation study. A U-Net was trained on about 4000 image pairs from geometric phantoms, then tuned on 250 pairs from a head-like phantom.
- [COBRA2026](https://doi.org/10.48550/arXiv.2607.20037) (title only): a public set of pelvic CBCT projections. Possible later test on real data, after its licence is checked.
