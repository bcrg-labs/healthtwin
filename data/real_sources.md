<!--
SPDX-FileCopyrightText: 2026 HealthTwin contributors
SPDX-License-Identifier: CC-BY-4.0
-->

# Real data sources

Real wearable data are never stored in this repository. `scripts/get_real_data.sh`
downloads them into the folder named by `HEALTHTWIN_REAL_DIR`, outside the repository.
This file records where each data set comes from, its licence, and checksums, so
that anyone can fetch the same bytes.

## PMData

| | |
| --- | --- |
| Official page | https://datasets.simula.no/pmdata/ |
| Download | https://datasets.simula.no/downloads/pmdata.zip |
| Size | 1,416,129,266 bytes |
| SHA-256 of the archive | `53a49d94a2e9713fb8a0fc57d4d9dec3e1e4d2ae866969cd1f7537a5bc125357` |
| Downloaded | 2026-11-15 |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the official page |
| Content | 16 persons, about 5 months (November 2019 to March 2020), Fitbit Versa 2 and self-reports |

Citation required by the terms of use:

> Thambawita, V., Hicks, S. A., Borgli, H., Stensland, H. K., Jha, D., Svensen, M. K.,
> Pettersen, S.-A., Johansen, D., Johansen, H. D., Pettersen, S. D., Nordvang, S.,
> Pedersen, S., Gjerdrum, A., Gronli, T.-M., Fredriksen, P. M., Eg, R., Hansen, K.,
> Fagernes, S., Claudi, C., Biorn-Hansen, A., Nguyen, D. T. D., Kupka, T., Hammer, H. L.,
> Jain, R., Riegler, M. A., and Halvorsen, P. PMData: A Sports Logging Dataset.
> Proceedings of the 11th ACM Multimedia Systems Conference (MMSys '20), 231 to 236.
> https://doi.org/10.1145/3339825.3394926

Only the official Simula page is used. At least one mirror states a different
licence and must not be used.

### What is read

Three files per participant, and nothing else from the archive:

- `fitbit/resting_heart_rate.json`: one record per day; the daily value is the
  nested field `value.value` (a value of 0 means "no value").
- `fitbit/steps.json`: one record per minute; summed to the calendar day.
- `fitbit/sleep.json`: one record per sleep log; minutes asleep of the main sleep of
  the day (`dateOfSleep`).

The field names are read from the files by `healthtwin.real.pmdata`.

### Changes made to the data

The licence asks to indicate changes. The derived daily series differ from the
files as follows:

- Minute steps are summed to days. Sleep logs that are repeated in a file (same
  `logId`; 61 in total) are counted once; naps are not counted.
- Participants p12 and p13 have no resting heart rate file in the archive and are
  not used.
- For each participant the longest stretch with at most 2 consecutive missing days
  is used. Missing days inside it are filled with the previous day's value.
  Participants with fewer than 80 days in that stretch are not used.
- The resting heart rate is rounded to whole beats per minute, as the audited field
  is an integer.

| Participant | Days in the stretch | Days filled | Used |
| --- | --- | --- | --- |
| p01 | 151 | 1 | yes |
| p02 | 90 | 3 | yes |
| p03 | 64 | 13 | no (too short) |
| p04 | 35 | 0 | no (too short) |
| p05 | 33 | 3 | no (too short) |
| p06 | 151 | 1 | yes |
| p07 | 146 | 4 | yes |
| p08 | 105 | 4 | yes |
| p09 | 152 | 18 | yes |
| p10 | 56 | 4 | no (too short) |
| p11 | 80 | 0 | yes |
| p14 | 89 | 9 | yes |
| p15 | 143 | 1 | yes |
| p16 | 152 | 5 | yes |

The long-horizon runs resample these days by a block bootstrap. Resampled series
are not recorded data and are labelled as such wherever they appear.

### SHA-256 of the extracted files

Printed by `scripts/get_real_data.sh` (sha256, bytes, path under `pmdata/`):

```text
f18937b69bc5501e2a0f9da5a063c40ec55112bcd346baa41f5974c3cb3ab86d       18890  p01/fitbit/resting_heart_rate.json
3e140bfcb86856861ca3a70c48fefaf50c3764d588e0c53afbf62ed1734846d8      544294  p01/fitbit/sleep.json
24149da71e88fc8d1c058ba932f4bda8acc48821b596dbdb88fc7cd66075429b    11203988  p01/fitbit/steps.json
f477f28122db257adc773d45995f0cfc98c3cdddf5d44d881c9f367d3c424b55       11253  p02/fitbit/resting_heart_rate.json
fcd1f4fbe8a5d066cd3c1ecfed1cd4072cced6efe544e80f346f00ab488b9841      541442  p02/fitbit/sleep.json
9ea3ccb41615066de51a829827acf190d91b019a50785c390709cfdc921887c5     5520756  p02/fitbit/steps.json
fa9c66fa7267634a15aec3f9b9b4ec0b6653862e4dc2344a01e24fa9728f2c72       17165  p03/fitbit/resting_heart_rate.json
ac2c7d9ff40cc6e8d35b56762c66f147145a3582161b75ad00c957683da86417      317602  p03/fitbit/sleep.json
248b569e4b8ccb77c71b108c26105797df52d89762b4b344f23c80db503a9b42     2720044  p03/fitbit/steps.json
ad6c39948154c2700310040b0b1e2f9be49db257f53c7f776555882355d4ec02        4336  p04/fitbit/resting_heart_rate.json
0e8ee4e38fd1d3c01397210eb9470b946c1bd99c8e4f18d8cae3b8b3ed224ec3      695593  p04/fitbit/sleep.json
c60f82fda204f89a6004b3792f88f2f903cf260d38d63f5fc29c4d89c2c1d443     4443147  p04/fitbit/steps.json
36a7f39f4a6ca1ed3142973a25928398b8481b2a784c4ed7caf7e2374d5f0fb9       11502  p05/fitbit/resting_heart_rate.json
1111bf74616bf2994164d15631e3b31cb49ae6ea612f8cfb27724ccbe5e5a8e0      441897  p05/fitbit/sleep.json
3dc29f62d810e0fde2630392eedb692dfb5970bca346bd51e1406cc736429c28     5711633  p05/fitbit/steps.json
f8e0e50f0bc5f437622ccf9b4e98a8c6bf8c5e753974e94153be7399cdac13dc       18809  p06/fitbit/resting_heart_rate.json
d965ca077205e078250743a41f2f1236510b40636f9c853ce76fe434b5f2a2ef      554900  p06/fitbit/sleep.json
b7e447816bfb838707b6307fb94c9cc574a346a11e9459b7fce23de0c9dc517f     6058609  p06/fitbit/steps.json
8d7d1329420b70ece5b8fffb8089b99956ed722c0938937e7c1b20508be89999       18246  p07/fitbit/resting_heart_rate.json
f47eb7a7bbaab0dfccd3de36a8838ebfe7d1a03a21f088d2d043797c9276d32d      597772  p07/fitbit/sleep.json
9834642cd9056ed5545535e812375f09b881df1faf3bc4de7cd222efb49f6c20     5557049  p07/fitbit/steps.json
7ee1300d4060d3ee4079c6214cdc7139359112f865cb1a80467d6ec8dd6e7234       17629  p08/fitbit/resting_heart_rate.json
4d9b91c57acd63435cf9b1218025d2408852e3359dce26952e76c88c6a3e1cab      664136  p08/fitbit/sleep.json
b45df9a9904627abbec7317264bf1602570ffca6a4d514f13936f7ab01cb7de9     5168033  p08/fitbit/steps.json
08c6482d64fb1f81900d6a20ad77b195bbbed72b6b7f67d286ffaaaca3835d5d       18709  p09/fitbit/resting_heart_rate.json
182475ce0926229b411a933f466be3cced8372ae6d9ab82fe9334e27bc6caa48      663656  p09/fitbit/sleep.json
d7cec94a9dae62a26a6fcfad51d73d8ea6cedd5566676bf2a904b2abc23e640d     4369720  p09/fitbit/steps.json
b6cf561a146c2cf13cefccf8cc976f9b211cec828ebcd892fe683d8653107272       17043  p10/fitbit/resting_heart_rate.json
ac4024122ea44c4630744a4bfaeabadd92493dd9f2e4c60240a38d9314cdf54a      424438  p10/fitbit/sleep.json
d46be87c28bf9cb5def02e6db1fbedb3e8a334ed195213f27e5f8da314645624     3878359  p10/fitbit/steps.json
408a5b6943c8fedb441e54f23bfba33c561f21bd4f809a86f062b09f49d7eee3       11551  p11/fitbit/resting_heart_rate.json
b762cf47f84045a99ae63cf06f3348aedc9f53aadaaf38681b09b62dfe5f5d4c      524316  p11/fitbit/sleep.json
d66ea4ab6041be1267925ff5245ec9d5b14c9f99db90c26dcf3e237cbd2e4c05     4778957  p11/fitbit/steps.json
8f25b58243a305c2badf0e226db1200d136b91326d606df4319078592dc2aaa1        9948  p12/fitbit/sleep.json
4371aa89321fbc795db51cfd5384253999673e348ff9ec2a286a66e5b01c1da7     4299815  p12/fitbit/steps.json
cb9267f657f51693794564e9559f2f0fb1ad742dc90eaec20c308e124c082c69      236105  p13/fitbit/sleep.json
84ce5a99c98dc7f548f7ef0db6af951cffc49eb692bde1c1ebbb0dc681ea7be9     2499782  p13/fitbit/steps.json
0e8ae7137866c41a3ea708760aa638417334a0929d5ee843bc6c6377bf28471e       16980  p14/fitbit/resting_heart_rate.json
7da7f8a05991e2bab3a6adeb222573158b5619d0a53a2f80b28cc2edab38dd30      605040  p14/fitbit/sleep.json
5c43d75a4bd5a77fd3bd98c35307cbe2a81d2edf12928dc3eb617c488ca66e64     3534888  p14/fitbit/steps.json
75df5401e71dc11baf39521ec6288ea22edd842fa425ad570ab693725fea1e9e       17959  p15/fitbit/resting_heart_rate.json
4f32345095951a4306a90ef90be128c49f1262dc10b3fd8c496e020e040c0fd1      684606  p15/fitbit/sleep.json
1b5ba056489de7646d8e415e9c60aa35e1455d3833ad2965fa41ff4a9c816776     5049018  p15/fitbit/steps.json
347c36a1b354e9e70785dbc448b74fb7be96a0591bfade9d2ccb9926f30512b9       18836  p16/fitbit/resting_heart_rate.json
5acf6b34ce75206620da6838d0e2cb94e09b4e4ccb60a700806fbdd8c392a78b      718981  p16/fitbit/sleep.json
89a60d64417064f7e8883db59e9d0d050ba9f8dfd34e6083cc13b3ca5b9c1f11     4015489  p16/fitbit/steps.json
```

## LifeSnaps (not downloaded, not used)

Nothing of LifeSnaps has been downloaded. This section records what the public
Zenodo metadata said on 2026-11-16, so that the decision to use it can be taken.

| | |
| --- | --- |
| Title | LifeSnaps: a 4-month multi-modal dataset capturing unobtrusive snapshots of our lives in the wild |
| Open record | https://zenodo.org/records/7229547 (DOI 10.5281/zenodo.7229547, version 4) |
| All versions | DOI 10.5281/zenodo.6826682 |
| Access | open |
| Licence | Creative Commons Attribution 4.0 International (CC BY 4.0), as stated in the record |
| File | `rais_anonymized.zip`, 615,037,493 bytes, MD5 `726afe263ab4b900a721eac19b2ca13a` (as listed by Zenodo) |
| Content | 71 participants, Fitbit Sense, surveys and momentary assessments; a MongoDB dump and CSV files at daily and hourly granularity |
| Article | Scientific Data, DOI 10.1038/s41597-022-01764-x |

A restricted record of the same data set exists (https://zenodo.org/records/6832186,
version 2, no licence stated). It must not be used; only the open record above.

Not yet checked, and to be checked on the files themselves before any use:

- the name and the unit of the daily resting heart rate column in the CSV files;
- how many days each participant has. The study ran in two rounds of about 8 weeks,
  so a participant may have about 56 days. Under the rule used for PMData (at least
  80 days in a stretch, 28 of them warm-up) most participants would be left out; a
  rule for shorter series would have to be decided first;
- the pattern of missing days.
