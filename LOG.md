# Seppia · Research Lab Event Log

Format: `<YYYY-MM-DD HH:MM> <id> <what> <number>`

2026-12-01 23:25 BASELINE wave1 e0ea500 CPU-host+GGUFv3+6-seams+text/image+serve/web+CLI 19/19_cpu_tests_pass 0_perf_lint_violations
2026-12-01 23:35 LAB-INIT R0 created briefs/HOUSE.md PLAN.md SCHEDULE.md LOG.md briefs/R0/S0-01.md briefs/R0/S0-02.md target=RTX4090_only
2026-12-02 00:34 S0-01 Hold1_silicon_ceilings+docs/ceilings.md GDDR6X_read=959.6GB/s D2D=919.6GB/s L2_64M=5036.7GB/s_cliff@96M=2189.8GB/s TC_BF16=329.9TF_INT8=675.8TOPS_FP8=639.8TF graph500=249.5us_vs_eager=582.1us bare_int8_k8v4_4K=238.7tok/s 500K_k8v4_fit=500.7K_safe
2026-12-02 00:52 S0-02 sm89-release-build+gates build=241/241_0warn_0spills_0lint cpu=19/19 l0=6/9(3_tie_outliers_0_loosened) l1=5/5+1skip(graph_bit_exact+reuse_park_fixed) smoke_4090=173.6_plain/204.3_dspark_tok_s
2026-12-02 02:24 S0-02B dspark-shortlist+l0-9of9 build=0warn_0spills_0lint cpu=19/19 l0=9/9(0_tol_loosened) l1=5/5+1skip bench512_4090=180.3/180.4_plain_vs_292.4(2.77)/292.1(2.69)_dspark_tok_s code1024=323.0(3.17)
2026-12-02 09:59 S0-03 r0-unslop+caches+benchv3+profile+pr build=0warn_0spills_0lint cpu=22/22 l0=9/9 l1=5/5+1skip short+code=257.25tok/s(2.32/v) agent=256.08tok/s(2.56/v) long32k=306.23tok/s_11.09K_pre
2026-12-02 11:58 S1-08 r1-gates+benchv3+nsys+pr2 cpu=22/22 l0=9/9 l1=5/5+1skip lint=0 plain=186.81(+5.0%) dspark_short_code=274.91(+6.9%) mt_bench=234.47 humaneval=319.51 agent=262.16 long32k=11.55K_pre/301.4_dec long224k=220.65(+14.3%) long500k=FIT(5.16K_pre/158.6_dec) w8_gpu=12.32ms(-1.94ms) net_code_loc=-2608
2026-12-02 13:35 S2-09 r2-gates+benchv3+nsys+pr3 cpu=22/22 l0=9/9 l1=5/5+1skip lint=0 plain=194.04(+3.9%_nsys196.7) dspark_low=283.07(+3.0%) dspark_high=286.97 mt_bench=237.89/251.19 humaneval=326.22/305.80 agent=291.01/321.20(+11.0%/+22.5%) agent_ttft=79.31ms long32k=12.30K_pre(+6.5%)/344.1_dec(+14.2%) long224k=8.15K_pre(+6.7%)/218.0_dec long500k=FIT(5.49K_pre(+6.5%)/154.7_dec) w8_gpu=12.17ms(-96_launches) pf32k_chunk=160.9ms(-13.4ms)
2026-12-02 15:39 S3-08B r3-gates+3090-benchv3+pr4 sha=51bf11f build=0warn_0spills(2269_sm89+2428_sm86) lint=0 cpu=22/22 l0_4090=9/9(fp8_wgemm) 3090_full=22/22cpu_9/9l0_5/5l1_plain=150.5_short+code=212.3/216.8_agent=227.4/246.7_4K=5824/230.9_32K=5257/236.4_224K=3163/184.5_500K=2017/129.5 butcher_loc=-238
2026-12-02 17:42 S4-09 r4-gates+3090-benchv3+nsys+pr5 sha=83b117d lint=0 cpu=22/22 l0=10/10(pruned_unembed+tree22) l1=5/5+1skip(model_prefill_sm86_fixed) 3090_plain=152.2(+1.1%) 3090_short+code=224.4(+5.7%)/227.0(+4.7%_beats_ingine_221.2) 3090_agent=218.9/250.5 3090_4K=5741/246.8 3090_32K=5219/245.4 3090_224K=3116/169.0 3090_500K=1995/141.6(+9.4%_B_ok) 3090_nsys_w1=6.33ms_w8=14.31ms_pf32k=367.1ms 4090=deferred_comfyui
