# Numbers quoted in the text

This file lists, by section, each number quoted in the text of the paper and its Appendix, with the program and output file that produce it. Step names are those of `run_all.py`; section titles in quotation marks refer to `README.md`.

## From the abstract to Section 4.1

Use the section numbers to locate each statement in the paper. The last column gives the program and output file, or the source table or formula when no separate run is needed.

| Location | Reported result | Step and output or source |
|---|---|---|
| **Abstract**<br>**§§ 1, 3.5, 7** | The exclusion threshold is 1.6 to 2.7% in quality units, about 2% in the central calibration. The reported values are 2.7%, 2.0% and 1.6%. The threshold is a fifth to a third of a typical improving draw. The optimal step rules out 34 to 48% of draws. | `text_numbers_v12`, part (1)<br>`text_numbers_v12.out` |
| **Abstract**<br>**§ 1** | False denials break even at a third for random refusals, a seventh for largest first and 63% for smallest first. False grants break even at about 70% with one holder and a third with four. | `verify_intro` → `verify_intro.out`<br>`p1_size_refusals` and `fg_limit` (files for Tables 5 and 6). For 70%, see also `text_numbers_v12`, part (3). |
| **§ 1** | With slow arrival, the break-even false-denial rate is 12 to 17%. | `table5`<br>`table5.out` (Table 7) |
| **§ 3.1**<br>**After Prop. 2** | The single-peak check covers 6,000 random draws. | Run `t3_beta` separately in `supplementary/single_peak_P2/`. See "The single-peak certificate". |
| **§ 3.4** | With one holder, exclusion and laissez-faire cross at about 1.2 typical improvements. | `settle_lf`<br>`settle_lf.out` (Table 2) |
| **§ 3.5** | Growth is 0.07% when $\beta=\theta$. The mean sizes of improving draws are 12%, 7% and 5%. | `text_numbers_v8`, part (5)<br>`text_numbers_v8.out` |
| **§ 3.5** | Mean patent life is 4 to 7 years, versus 15 in the baseline. The optimal inventive step is 0.47 to 0.66 of a typical improvement, versus 0.13 in the baseline. Reaches of 0.23 to 0.33 allow costless exclusion. Mean patented steps are 18%, 11% and 8%. The exclusion threshold is a sixth to a fifth of a typical patented invention. | `d4_calibration`<br>`settle_beta`<br>`text_numbers_v12`, part (1)<br>Tables 3, 4 and F.1 |
| **§ 3.5** | Break-even rate $\alpha^*$ and consumption gaps under the alternative growth calibration. | `split_gaps`<br>`split_gaps.out` (Table D.1) |
| **§ 4.1** | Exclusion rules out 63%, 86% and 39% of improving draws. | Use the closed form $1-e^{-\varphi}$. |

## Sections 4.1 to 6 and Figure 3

| Location | Reported result | Step and output or source |
|---|---|---|
| **§ 4.1**<br>**Footnote** | Across 4,869 random economies, the error from omitting $R$ averages 0.007 to 0.009 and reaches at most 0.12. | Run `t456` separately in `supplementary/single_peak_P2/`. See "The single-peak certificate". |
| **§ 4.1** | When $\beta=8/3$, omitting $R$ changes the result by up to about four hundredths. | `text_numbers_v12`, part (2)<br>`text_numbers_v12.out` |
| **§ 4.2**<br>**Prop. 8** | The blocking-patent cutoff $\bar x$ is 0.747. | `p2_blocking`<br>`p2_blocking.out` |
| **§ 5.1** | At finite arrival rates, the baseline exclusion thresholds are 1.89%, 1.62% and 1.59%. | `v9_checks`, part (c)<br>`v9_checks.out` |
| **§ 5.1**<br>**Figure 2** | Reported departures from the limit threshold $\bar s_M$ are within 7%, 38 to 56% above and 74 to 87% above. With $k=0.2$, the range is 28 to 37%. The threshold in quality units is 3 to 5%. | `d6_threshold_map`<br>`d6_threshold_map.out` |
| **§ 5.2** | Break-even rates at finite arrival rates. At half a typical improvement, exclusion costs 7.95, 4.18, 0.44 and zero log points. | `table5`<br>`table5.out` |
| **§ 5.3** | Frequency and size of the laissez-faire advantage (13%, at most 2%, and the values 0.0066 and 0.0097). | `table4_post`<br>`table4_post.out` (Tables C.2 and C.3) |
| **§ 5.3**<br>**Appendix C** | Median break-even rates without and with validation costs are 0.17 and 0.44, against 0.11 and 0.41. A second validating solution occurs in 4% of draws. | Run `table4` before `second_path_checks`, parts (1) and (2). Also run `table6_7`.<br>`second_path_checks.out`<br>`table6_7.out` |
| **§ 6** | Welfare gain as a share of the long-run gap, research employment shares, impact consumption and comparisons for $\beta=2/3$ and $\beta=8/3$. | Use the entries and ratios in Table 8. |
| **§ 6** | Years needed to close half the consumption gap. | `trans_prose` → `trans_prose.out`<br>`d4_split_transition`<br>`d4_split_transition.out` |
| **§ 6** | Break-even rates on transition and balanced paths are within two percentage points of each other (one to eight points for false grants). Welfare losses under the size rule are 2.3 to 40.7 log points. | Use the entries in Table B.2. |
| **Figure 3**<br>**Caption and Appendix B.5** | Initial consumption loss, return to the old path and years needed to close half the gap. | `trans_figure` → `trans_figure.out`<br>`trans_prose` → `trans_prose.out` |

## Appendices A and B

The main run includes the simulation, solver comparisons and transition calculations below. Run the interval certificates and numerical searches separately.

| Location | Reported result | Step and output or source |
|---|---|---|
| **A**<br>**Omitted static distortion** | Mean profit shares at the total steps selected under the two rules. | `text_numbers_v8`, part (1)<br>`text_numbers_v8.out` |
| **A**<br>**After Lemma A.2** | The baseline bound $s_{M,2}$ is about 3. | `appendix_numbers`, part (1)<br>`appendix_numbers.out` |
| **A**<br>**Proof of Theorem 1(a)** | The bound on reach is 5 to 10 typical improvements. | `thm1a_K`<br>`thm1a_K.out` |
| **B.1** | Compare the line-state calculations with an event-by-event simulation of eight draws, each with 2,000,000 episodes. | `mix_sim`<br>`mix_sim.out` |
| **B.2** | Across 11,794 balanced paths the solvers agree to within $9\times10^{-14}$ for free entry, $5\times10^{-15}$ for growth and $1.3\times10^{-13}$ for the level index. | `mix3_verify`<br>First lines of `mix3_verify.out` |
| **B.3** | The interval certificate for the single-peak property covers 23,197 and 32,081 certified boxes. The exercise also includes 40 negative controls. | Separate runs in `supplementary/`. See "The single-peak certificate". |
| **B.4** | Searches for Numerical result 1 and evaluation of the remainder $R$. | Separate runs in `supplementary/`. See "The single-peak certificate" and "Searches for Numerical result 1". |
| **B.4**<br>**Last row** | Independent calculation of the transition by finite-difference relaxation. | `trans_verify`<br>`d3_transition_checks`<br>`trans_verify.out`<br>`d3_transition_checks.out` |
| **B.5** | Local determinacy, a residual below $5\times10^{-15}$, smoothing at the corner and solver damping of 0.3 and 0.05. The ratio $\mu/\Delta$ ranges from 0.48 to 0.70. | `d3_transition_checks`<br>`text_numbers_v8`, part (2)<br>`d3_transition_checks.out`<br>`text_numbers_v8.out` |
| **B.5**<br>**Idle research** | In the remaining cells, $R_I$ exceeds $1-h_O$ by 39 to 204%. Idle spells last 8, 32, 83, 100 and 81 years. | `text_numbers_v8`, part (4)<br>`trans_reverse`<br>`text_numbers_v8.out`<br>`trans_reverse.out` |

## Appendices C to F

| Location | Reported result | Step and output or source |
|---|---|---|
| **C** | Numerical statements in "Laissez-faire against the inventorship rule" and "Random economies". | `table4_post`, `second_path_checks` and `table6_7`<br>Tables C.1 to C.3 and `second_path_checks.out` |
| **C**<br>**After Prop. C.2** | At half a typical improvement, a second path requires a validation cost of $k\ge0.54$. At one typical improvement, the required cost exceeds the maximum sampled cost. | `appendix_numbers`, part (2)<br>`appendix_numbers.out` |
| **C**<br>**After Prop. C.2** | Multiple validating solutions occur in 4% of economies. Choosing the highest solution puts laissez-faire ahead in three percent of economies instead of one percent. | `table6_7` and `table4_post`<br>Table C.2 |
| **D** | Values quoted from Tables D.1 and D.2. | `split_gaps` and `d4_split_transition` |
| **E** | Blocking-patent cutoffs $\bar x$ are 0.747 and 0.677. The displacement comparison gives 0.698 and 0.361. At half a typical improvement, the cutoffs are 0.19 and 0.13. | `p2_blocking`<br>`p2_blocking.out` |
| **E**<br>**Magnitudes** | The level-index gaps are 61.575 and 63.165 log points. The break-even rate is 0.968. | `text_numbers_v12`, part (4)<br>`text_numbers_v12.out` |
| **F** | Mean patent life and the share of draws refused at the optimal inventive step. | `d4_calibration`<br>Table F.1 |
