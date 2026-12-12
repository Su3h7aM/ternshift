# jq library for scripts/ab and scripts/bench-main: run-record statistics,
# the regression flag, radeontop summarising and the per-kernel diff.
# Behaviour follows the original ab_bench.py; scripts/ab --self-test pins it.
# Input records are run objects emitted by scripts/lib/ab.sh (JSON lines).

# median of an array of numbers (null when empty).
def ab_median:
  if length == 0 then null
  else sort | .[length / 2 | floor] as $m
       | if length % 2 == 1 then $m else ($m + .[length / 2 - 1]) / 2 end
  end;

def ab_valid_rates:
  type == "object" and
  all((.prefill_tok_s, .decode_tok_s); type == "number" and isfinite and . > 0);

# {median, spread} with spread = (max-min)/2 across reps (0 for one rep).
def ab_median_spread:
  {median: ab_median,
   spread: (if length <= 1 then 0 else ((max - min) / 2) end)};

# REGRESSION when the candidate is worse by more than
# max(2% of reference, 2x pooled spread); higher is better for every metric.
def ab_is_regression($ref; $cand):
  ($ref.median != null) and ($cand.median != null) and ($ref.median > 0)
  and (($ref.median - $cand.median) >
       ([0.02 * $ref.median, ($ref.spread + $cand.spread)] | max));

# compare_metric(REF_VALUES; CAND_VALUES) ->
#   {reference_median, reference_spread, candidate_median, candidate_spread, delta_pct, regression}
def ab_compare($ref_values; $cand_values):
  ($ref_values | ab_median_spread) as $r
  | ($cand_values | ab_median_spread) as $c
  | {reference_median: $r.median, reference_spread: $r.spread,
     candidate_median: $c.median, candidate_spread: $c.spread,
     delta_pct: (if $r.median then 100 * ($c.median / $r.median - 1) else null end),
     regression: ab_is_regression($r; $c)};

# values(RECORDS; CASE_KEY; ARM; METRIC): accepted timed values for one cell.
def ab_values($records; $case; $arm; $metric):
  [ $records[]
    | select(.accepted != false and .timed == true and .instrumented != true
             and .case_key == $case and .arm == $arm and .rates != null)
    | .rates[$metric] ]
  | map(select(. != null));

# acceptance_median(RECORDS; CASE_KEY; ARM) -> {acceptance_rate, accepted_per_round} or null values.
def ab_acceptance($records; $case; $arm):
  ([ $records[]
     | select(.accepted != false and .timed == true and .case_key == $case and .arm == $arm
              and .acceptance != null)
     | .acceptance ]) as $vals
  | {acceptance_rate: ([$vals[].acceptance_rate | select(. != null)] | ab_median),
     accepted_per_round: ([$vals[].accepted_per_round | select(. != null)] | ab_median),
     accepted: ($vals[0].accepted // null), drafted: ($vals[0].drafted // null)};

# radeontop summary over parsed samples [{gpu_busy_pct, vram_mb, mclk_ghz, sclk_ghz}]:
# Skip a clock if its DPM levels are unavailable.
def ab_low_run($key; $below):
  reduce .[] as $s ({run: 0, worst: 0};
    .run = (if $s[$key] < $below then .run + 1 else 0 end)
    | .worst = ([.worst, .run] | max))
  | .worst;

def ab_radeontop_summary($set_sclk; $set_mclk):
  if length == 0 then null
  else
    (if $set_sclk then ab_low_run("sclk_ghz"; 0.95 * $set_sclk) else 0 end) as $sclk_low
    | (if $set_mclk then ab_low_run("mclk_ghz"; 0.95 * $set_mclk) else 0 end) as $mclk_low
    | {samples: length,
       mean_busy_pct: (map(.gpu_busy_pct) | add / length),
       peak_vram_mib: (map(.vram_mb) | max),
       sclk_mean_ghz: (map(.sclk_ghz) | add / length),
       sclk_min_ghz: (map(.sclk_ghz) | min),
       mclk_mean_ghz: (map(.mclk_ghz) | add / length),
       mclk_min_ghz: (map(.mclk_ghz) | min),
       throttled: ($sclk_low >= 4 or $mclk_low >= 4),
       throttle_reason: (([ (if $sclk_low >= 4 then "sclk below 95% of \($set_sclk) GHz for \($sclk_low) samples" else empty end),
                              (if $mclk_low >= 4 then "mclk below 95% of \($set_mclk) GHz for \($mclk_low) samples" else empty end) ]
                          | if length == 0 then null else join("; ") end))}
  end;

# kernel maps {name: ms_per_token} -> diff rows sorted by |delta| descending.
def ab_kernel_phase($ref; $cand):
  (($ref // {}) + ($cand // {})) as $all
  | [ $all | keys[] as $name
      | {kernel: $name,
         reference_ms_per_token: ($ref[$name] // null),
         candidate_ms_per_token: ($cand[$name] // null),
         diff_ms_per_token: (if $ref[$name] != null and $cand[$name] != null
                              then $cand[$name] - $ref[$name] else null end)} ]
  | sort_by(if .diff_ms_per_token == null then -1 else (.diff_ms_per_token | fabs) end)
  | reverse
  | .[:15];

def ab_kernel_diff($ref; $cand):
  {prefill: ab_kernel_phase($ref.prefill; $cand.prefill),
   decode: ab_kernel_phase($ref.decode; $cand.decode)};

# {name: ms_per_token} map from a --metrics-json capture, one phase.
def ab_kernel_map($phase):
  ((if $phase == "prefill" then (.prefill_shaders // []) else (.decode_shaders // []) end)
   | map({key: .name, value: .ms_per_token}) | from_entries);

# Arm GPU aggregate over accepted timed records.
def ab_gpu_summary($arm):
  ([.[] | select(.arm == $arm and .gpu != null and .accepted != false and .timed == true) | .gpu]) as $rows
  | if ($rows | length) == 0 then null
    else {mean_busy_pct: ($rows | map(.mean_busy_pct) | add / length),
          sclk_min_ghz: ($rows | map(.sclk_min_ghz) | min),
          sclk_mean_ghz: ($rows | map(.sclk_mean_ghz) | add / length),
          mclk_min_ghz: ($rows | map(.mclk_min_ghz) | min),
          mclk_mean_ghz: ($rows | map(.mclk_mean_ghz) | add / length),
          peak_vram_mib: ($rows | map(.peak_vram_mib) | max)}
    end;

def ab_pair_matches:
  length == 2 and (map(.arm) | sort) == ["candidate", "reference"]
  and .[0].residency_map.slabs != null and .[0].residency_map.map != null
  and .[0].residency_map == .[1].residency_map;

def ab_residency:
  def arm_maps($arm):
    map(select(.arm == $arm and .residency_map != null)
        | [.residency_map.slabs, .residency_map.map])
    | {runs_with_map: length, maps: unique};
  map(select(.accepted != false and .timed and .model == "qwen4" and .residency == "frozen"))
  | {reference: arm_maps("reference"), candidate: arm_maps("candidate"),
     match: (length > 0 and (group_by(.case_key, .tag) | all(ab_pair_matches)))};

# Number formatting for the markdown report: null -> em dash, else fixed digits
# (rounded half away from zero, sign handled separately).
def ab_fmt($digits):
  if . == null then "—"
  else (if . < 0 then "-" else "" end) as $sign
       | ((. | fabs) * pow(10; $digits) + 0.5 | floor) as $scaled
       | (if $digits == 0 then ($scaled | tostring)
          else (($scaled | tostring) | (if length <= $digits then ("0" * ($digits - length + 1) + .) else . end) | . as $s
                | ($s[: ($s | length) - $digits]) + "." + ($s[-$digits:])) end) as $body
       | $sign + $body
  end;

# Comparisons for every case: decode per mode, prefill from plain runs.
# Input: {cases: [...]} (each with .key/.mode/.model/.size/.mode_label/.residency)
# with --argjson records.
def ab_comparisons($records):
  [ .cases[] as $case
    | ($case + {informational: ($case.informational // false),
                acceptance: {reference: ab_acceptance($records; $case.key; "reference"),
                             candidate: ab_acceptance($records; $case.key; "candidate")}}) as $base
    | (ab_compare(ab_values($records; $case.key; "reference"; "decode_tok_s");
                  ab_values($records; $case.key; "candidate"; "decode_tok_s"))
       + $base + {metric: "decode_tok_s"}),
      (if $case.mode == "plain" and ($case.informational | not) then
         (ab_compare(ab_values($records; $case.key; "reference"; "prefill_tok_s");
                     ab_values($records; $case.key; "candidate"; "prefill_tok_s"))
          + $base + {metric: "prefill_tok_s",
                     acceptance: {reference: null, candidate: null}})
       else empty end) ];

# Latest instrumented kernel maps per model, diffed candidate - reference.
def ab_kernel_diffs($records):
  def latest($arm; $model):
    ([$records[] | select(.instrumented == true and .arm == $arm and .model == $model and .kernels != null)] | last) // null;
  reduce ["lfm3", "qwen4"][] as $model ({};
    (latest("reference"; $model)) as $r | (latest("candidate"; $model)) as $c
    | if $r and $c then .[$model] = ab_kernel_diff($r.kernels; $c.kernels) else . end);

# Median decode/prefill/acceptance for one case key and arm (bench-main rows).
def ab_case_medians($records; $key; $arm):
  {decode: (ab_values($records; $key; $arm; "decode_tok_s") | ab_median),
   prefill: (ab_values($records; $key; $arm; "prefill_tok_s") | ab_median)}
  + ab_acceptance($records; $key; $arm);
