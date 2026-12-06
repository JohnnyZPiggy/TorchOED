# #1119 run3 CPU/CUDA curves: BLOCKED, verified partial checkpoint
Raw RUNNING;counts{'PASS': 74, 'RUNNING': 1, 'NOT_RUN': 45};no completed curve;driver exit/pre-stop protocol FAIL;no extrapolation.
Libraryd0fe995ddacb42b381ce79f790961eb9cf15d048;driver6af0ca6769c55c75cb573aa6770ea7d03cf40c83;blobafd37d4160a621d459fa44d121c62f7412326950 (pushed before allocation).
Tesla T4,capability[7, 5],driver580.82.07;Python3.13.16,torch2.14.1+cu130,CUDA13.0;CLI0.7.4.
CPUIntel(R) Xeon(R) CPU @ 2.00GHz,all2threads;p10,float64,tol1e-6,seeds0-4;generation/transfer excluded;CUDA synchronized.
|m|criterion|method|CPU median [min,max] seconds;n|CUDA median [min,max] seconds;n|CUDA/CPU speed|
|---:|---|---|---|---|---:|
|10000|D|pairwise|1.909605 [0.681535,4.022786];5|2.459030 [1.044805,3.503239];5|0.680591|
|10000|D|away|2.852241 [0.982277,3.155214];5|3.184360 [1.443577,4.838864];5|0.717116|
|10000|A|pairwise|4.990218 [2.901386,10.446615];5|4.385193 [4.081258,10.528199];5|0.992251|
|10000|A|away|7.995500 [6.011213,18.180461];5|4.572371 [4.098848,12.886307];5|1.515026|
|100000|D|pairwise|6.902505 [3.794231,8.196002];5|2.984958 [2.706536,4.276835];5|2.072825|
|100000|D|away|7.629381 [6.979090,8.907447];4|3.969410 [3.742543,4.610180];4|2.029166|
|100000|A|pairwise|58.492680 [40.947258,92.622063];4|12.514699 [8.740436,20.045729];4|4.670638|
|100000|A|away|101.673143 [84.424405,238.648294];4|21.592106 [17.227423,50.282100];4|4.755731|
|1000000|D|pairwise|NOT_RUN;0|NOT_RUN;0|NOT_RUN|
|1000000|D|away|NOT_RUN;0|NOT_RUN;0|NOT_RUN|
|1000000|A|pairwise|NOT_RUN;0|NOT_RUN;0|NOT_RUN|
|1000000|A|away|NOT_RUN;0|NOT_RUN;0|NOT_RUN|
Bounds met74/74;max CPU/CUDA relative value difference5.479139445803967e-12;max away/pairwise1.2967476687485213e-11.
CUDA/CPU speed=median paired CPU seconds/CUDA seconds;only observed PASS rows tabulated;no m1000000 evidence.
Guard15:59:12.389568UTC:assignment readback0;root cause NOT_VERIFIED. Local automatic custody then NameError;no exit marker;remaining rows interrupted/NOT_RUN.
Verified raw SHA256/remote2c92d151e7c81c446a312cade22d8ece5022f7020f434439a47e7aa4aea606b1,50760bytes;download15:59:18.505892UTC,after assignment-zero readback;raw bytes unchanged.
Recovery commit74c6d74129ed60cecfdb37663446f31b67595fde pushed BEFORE manual stop but AFTER assignment-zero readback;automatic pre-stop protocol FAIL;isolated custody variable repair self-check PASS,no rerun.
Run3CU0.43/0.59displayed/conservative;task(total)0.47/0.64;December27.98/31.13;balance266.91;task20/month200/hard185;billing may lag.
Colab runtime released:yes by authenticated0sessions/0assignments/0.00CU/hr;manual stop exit0 says session not found (no stop-success claim);controller ended.
Run1 BLOCKED custodyFAIL:local153c1a16734b42745c03bb00f840692f25c051688545ebfcf6d15b28e73593e4 vs remote1e4544eb50a2eb80ac86bef449f5ee4ed61d216fa3beef3e8b4bff9bc79b18d7;history633a0360. Run2NOT_RUN0CU.
Next change to try: verify the assignment-zero transition and the repaired custody failure path before an Architect-authorized follow-up.
