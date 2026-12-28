# jq library for scripts/ab: run-record statistics,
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

# radeontop summary over parsed samples [{gpu_busy_pct, vram_mb, mclk_ghz, sclk_ghz}].
# A clock more than 2% below the set maximum is a dip. A dip alone is not
# throttling: radeontop also logs startup and idle gaps, where DPM drops the
# clock at low load even in a fixed inference power mode. A dip counts as
# throttling only when the edge temperature is hot (above the cool target
# by more than 15 C) or the drop persists under sustained high busy (at
# least 3 samples at >=80% busy, a majority of the loaded samples).
def ab_clock_low($target):
  $target != null and ((. * 1000 | round) < (($target * 0.98) * 1000 | round));

def ab_sustained_low($clock; $target; $loaded_n):
  (map(select(.gpu_busy_pct >= 80 and ($target != null)
               and (.[$clock] | ab_clock_low($target)))) | length) as $low
  | $loaded_n >= 3 and $low >= 3 and $low * 2 >= $loaded_n;

def ab_radeontop_summary($set_sclk; $set_mclk; $max_temp_c; $cool_target_c):
  if length == 0 then null
  else
    (map(.sclk_ghz) | min) as $sclk
    | (map(.mclk_ghz) | min) as $mclk
    | ($max_temp_c != null and $cool_target_c != null and $max_temp_c > $cool_target_c + 15) as $hot
    | (map(select(.gpu_busy_pct >= 80)) | length) as $loaded_n
    | (ab_sustained_low("sclk_ghz"; $set_sclk; $loaded_n)) as $sustained_sclk
    | (ab_sustained_low("mclk_ghz"; $set_mclk; $loaded_n)) as $sustained_mclk
    | [if ($sclk | ab_clock_low($set_sclk)) then "sclk \($sclk) below \($set_sclk) GHz" else empty end,
       if ($mclk | ab_clock_low($set_mclk)) then "mclk \($mclk) below \($set_mclk) GHz" else empty end] as $dips
    | [if ($sclk | ab_clock_low($set_sclk)) and ($hot or $sustained_sclk)
       then "sclk \($sclk) below \($set_sclk) GHz" else empty end,
       if ($mclk | ab_clock_low($set_mclk)) and ($hot or $sustained_mclk)
       then "mclk \($mclk) below \($set_mclk) GHz" else empty end] as $drops
    | {samples: length,
       mean_busy_pct: (map(.gpu_busy_pct) | add / length),
       peak_vram_mib: (map(.vram_mb) | max),
       sclk_mean_ghz: (map(.sclk_ghz) | add / length),
       sclk_min_ghz: $sclk,
       mclk_mean_ghz: (map(.mclk_ghz) | add / length),
       mclk_min_ghz: $mclk,
       throttled: (if $drops != [] then true elif $set_sclk and $set_mclk then false else null end),
       throttle_reason: (if $drops != [] then $drops | join("; ") else null end),
       dip_reason: (if $dips != [] then $dips | join("; ") else null end)}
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

# {name: ms_per_token} map from `trace summary --json --within ZONE`.
# $tokens is the total of all repetitions in the windows.
def ab_kernel_map($tokens):
  if ($tokens // 0) <= 0 then {}
  else (.kernels // [])
    | map({key: .name, value: (.attr_ms / $tokens)}) | from_entries
  end;

# Why the summaries of a trace cannot give a kernel table, else "".
def ab_trace_error:
  if length != 2 then "cannot read both phases of the trace"
  elif any(.incomplete != []) then "incomplete trace: \(.[0].incomplete | join("; "))"
  elif any(.coverage.unknown != []) then "unknown GPU coverage: \(.[0].coverage.unknown | join("; "))"
  elif any(.coverage.lost != []) then "lost GPU lanes: \(.[0].coverage.lost | join("; "))"
  elif any(.coverage.window.missing > 0) then "missing GPU zones: \(map(.coverage.window.missing) | add)"
  else "" end;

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

# Median decode/prefill/acceptance for one case key and arm.
def ab_case_medians($records; $key; $arm):
  {decode: (ab_values($records; $key; $arm; "decode_tok_s") | ab_median),
   prefill: (ab_values($records; $key; $arm; "prefill_tok_s") | ab_median)}
  + ab_acceptance($records; $key; $arm);
