# #1119 CPU/CUDA curves: BLOCKED, provisional checkpoint only
Raw RUNNING; counts {'PASS': 12, 'RUNNING': 1, 'NOT_RUN': 107}; pre-stop hash/custody FAIL. No validated complete curve or extrapolation.
Library d0fe995ddacb42b381ce79f790961eb9cf15d048; driver commit ce11535b2aae1f5ea463a4758b19a96c29542d5e; blob 005bc639ed485fb74c20c454c064757ee1af61df (pushed before allocation).
Tesla T4,capability[7, 5],driver580.82.07;Python3.13.16,torch2.14.1+cu130,CUDA13.0;CLI0.7.4.
CPU Intel(R) Xeon(R) CPU @ 2.00GHz,all2threads;p10,float64,tol1e-6,seeds0-4;generation/transfer excluded from row timing;CUDA synchronized.
|m|criterion|method|CPU median [min,max] seconds; n|CUDA median [min,max] seconds; n|CUDA/CPU speed|
|---:|---|---|---|---|---:|
|10000|D|pairwise|2.549839 [2.417408,2.682270]; 2|1.639881 [1.176349,2.103412]; 2|1.665104|
|10000|D|away|1.021651 [1.010485,1.032817]; 2|1.658715 [1.537778,1.779652]; 2|0.619714|
|10000|A|pairwise|9.866154 [9.866154,9.866154]; 1|8.984515 [8.984515,8.984515]; 1|1.098129|
|10000|A|away|16.480966 [16.480966,16.480966]; 1|9.623871 [9.623871,9.623871]; 1|1.712509|
|100000|D|pairwise|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|100000|D|away|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|100000|A|pairwise|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|100000|A|away|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|1000000|D|pairwise|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|1000000|D|away|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|1000000|A|pairwise|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
|1000000|A|away|NOT_RUN; 0|NOT_RUN; 0|NOT_RUN|
All numbers above are provisional downloaded PASS-tagged rows,not custody-verified evidence;CUDA/CPU speed=median paired CPU seconds/CUDA seconds.
Reported bounds met 12/12;max device relative value difference 4.950004799562071e-15 (6pairs);max away/pairwise 4.3721563021363306e-12 (6pairs).
Process probe /proc/517/cmdline timed out after20s;guard12:46:48.569981UTC;exit marker unavailable;root cause NOT_VERIFIED;row<=1200s/science<=7200s/CLAIM deadline15:00UTC.
Local checkpoint SHA256 153c1a16734b42745c03bb00f840692f25c051688545ebfcf6d15b28e73593e4;last remote hash 1e4544eb50a2eb80ac86bef449f5ee4ed61d216fa3beef3e8b4bff9bc79b18d7;mismatch,no pre-stop results/hash commit. Raw bytes unchanged.
TaskCU0.04displayed/0.05conservative;December27.55/30.54;balance267.34;monthly200/hard185/task20;billing may lag.
Colab runtime released: yes;explicit stop exit0,cleanup confirmed;fresh0server sessions/0assignments/0.00CU/hr;controllers ended;no reallocation.
Next change to try: an Architect-scoped atomic checkpoint/hash snapshot and process-probe timeout diagnosis before a later authorized retry.
