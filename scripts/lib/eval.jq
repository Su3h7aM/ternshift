# jq library for scripts/eval: item construction, grading and report statistics.
# scripts/eval --self-test pins all contracts.

def letters: ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"];

def pystrip: gsub("^\\s+|\\s+$"; "");

def pyjson:
  if type == "object" then
    "{" + (to_entries | sort_by(.key) | map((.key | tojson) + ": " + (.value | pyjson)) | join(", ")) + "}"
  elif type == "array" then "[" + (map(pyjson) | join(", ")) + "]"
  else tojson end;

# ---- items ----------------------------------------------------------------

def item($id; $task; $question; $expected; $max_tokens):
  {id: $id, task: $task, question: $question, expected: $expected, max_tokens: $max_tokens};

def request:
  ("<|im_start|>user\n" + .question + "<|im_end|>\n<|im_start|>assistant\n<think></think>") as $prompt
  | if .max_tokens > 0 then {id, prompt: $prompt, max_tokens}
    else {id, prompt: ($prompt + "\nAnswer:"), choices: (.choices // [letters[:5][] | " " + .])} end;

# ENEM uses Portuguese suffix for continuity with earlier ENEM runs.
def request_pt:
  ("<|im_start|>user\n" + .question + "<|im_end|>\n<|im_start|>assistant\n<think></think>") as $prompt
  | if .max_tokens > 0 then {id, prompt: $prompt, max_tokens}
    else {id, prompt: ($prompt + "\nResposta:"), choices: (.choices // [letters[:5][] | " " + .])} end;

def item_request:
  if .task == "enem" or .task == "poscomp" then request_pt else request end;

# Replaces [[placeholder]] markers with row descriptions in order; null on count mismatch.
def enem_text:
  . as $row
  | ([$row.question] + $row.alternatives) as $texts
  | ($row.description) as $d
  | ($texts | map(split("[[placeholder]]") | length - 1) | add) as $count
  | if $count != ($d | length) then null
    else
      reduce $texts[] as $t ({i: 0, out: []};
        .i as $base
        | ($t | split("[[placeholder]]")) as $p
        | .out += [reduce range(0; $p | length) as $k ("";
            . + $p[$k] + (if $k < ($p | length) - 1 then $d[$base + $k] else "" end))]
        | .i += ($p | length - 1))
      | .out
    end;

# Generalized N-option multiple choice (4, 5, or 10 options).
def choice_item($dataset; $id; $question; $alts; $expected; $prompt_header):
  ($alts | length) as $n
  | if $n < 2 or $n > 10 or ($question | pystrip | length == 0)
       or ($alts | map(pystrip | length == 0) | any)
       or ((letters[:$n] | index($expected)) == null)
    then error("Invalid selected item \($id)")
    elif (([$question] + $alts) | map(test("<\\||</?think>")) | any)
    then error("Unexpected chat delimiter in \($id)")
    else
      ([range(0; $n) as $k | "\(letters[$k])) " + ($alts[$k] | pystrip)] | join("\n")) as $options
      | item($id; $dataset;
          $prompt_header + "\n\n" + ($question | pystrip) + "\n\n" + $options;
          $expected; 0)
        + {choices: [letters[:$n][] | " " + .]}
    end;

def needle_item($size; $rows):
  def lt($n): [2, 1, 0 | (($n / pow(26; .) | floor) % 26 + 97) | [.] | implode] | join(" ");
  [range(0; $rows) | [lt(. * 271 + 132), lt(. * 463 + 183)]] as $records
  | $records[($rows * 3 / 8 | floor)] as [$key, $answer]
  | ($records | map("record \(.[0]): code \(.[1])") | join("\n")) as $entries
  | item("needle/\($size)"; "needle-\($size)";
      "Read the catalog below and look up the code for record \"\($key)\".\n\n\($entries)\n\nWhat is the code for record \"\($key)\"? Return only the three code letters separated by spaces.";
      [$answer]; 20);

def multiple_choice_items($enem; $poscomp; $supergpqa; $mmlupro; $sysmc; $selection; $quick):
  (($selection.enem[] | if $quick then .[:1] else . end | .[]) as $id
   | ($enem[$id] // error("Unknown ENEM item \($id)")) as $row
   | ($row | enem_text) as $texts
   | if $texts == null then error("Cannot render image descriptions for \($id)")
     else choice_item("enem"; $id; $texts[0]; $texts[1:]; $row.label;
            "Responda somente com a letra da alternativa correta.") end),
  (($selection.poscomp[] | if $quick then .[:1] else . end | .[]) as $id
   | ($poscomp[$id] // error("Unknown POSCOMP item \($id)")) as $row
   | choice_item("poscomp"; "poscomp/\($id)";
       $row.question;
       [range(0; 5) as $k | $row.alternatives[$k] | ltrimstr("\(letters[$k])) ")];
       $row.answer;
       "Responda somente com a letra da alternativa correta.")),
  ((if $quick then
      ($supergpqa | group_by(.bucket) | map(.[:4]) | add)
    else $supergpqa end)[] as $row
   | choice_item("supergpqa"; $row.id; $row.question; $row.options; $row.answer;
       "Answer with only the letter of the correct option.")),
  ((if $quick then
      ($mmlupro | group_by(.category) | map(if .[0].category == "law" or .[0].category == "economics" then .[:2] else .[:3] end) | add)
    else $mmlupro end)[] as $row
   | choice_item("mmlu-pro"; $row.id; $row.question; $row.options; $row.answer;
       "Answer with only the letter of the correct option.")),
  ((if $quick then
      ($sysmc | group_by(.topic) | map(.[:2]) | add)
    else $sysmc end)[] as $row
   | choice_item("systems-mc"; $row.id; $row.question; $row.alternatives; $row.answer;
       "Answer with only the letter of the correct option."));

def code_items($codetasks; $quick):
  ($codetasks[] | select(($quick | not) or .quick)
   | item(.id; "code-" + .lang; .prompt; null; .max_tokens)
     + {lang: .lang, harness: .harness});

def generation_items($quick):
  item("tool-call/1"; "tool-call";
    "Return only a JSON object with keys \"name\" and \"arguments\". Call the tool \"dispatch_kernel\" with \"workgroup_size\": [64, 1, 1], \"dtype\": \"f16\", and \"sync\": true.";
    {name: "dispatch_kernel", arguments: {workgroup_size: [64, 1, 1], dtype: "f16", sync: true}}; 80),
  (if $quick then empty else needle_item("8k"; 813) end);

# ---- grading --------------------------------------------------------------

def normalized:
  explode | map(if . >= 65281 and . <= 65374 then . - 65248 elif . == 12288 or . == 160 then 32 else . end) | implode
  | ascii_downcase | pystrip | if endswith(".") then .[:-1] else . end;

def stream_has_duplicates:
  . as $paths
  | ($paths | length) as $n
  | any(range(0; $n) as $i | range(0; $n) as $j
        | select($i != $j) | ($paths[$i] | length) as $l
        | select($l <= ($paths[$j] | length) and $paths[$j][:$l] == $paths[$i]); true);

def finite: type == "number" and (isinfinite | not) and (isnan | not);

def is_mc_task:
  . == "enem" or . == "poscomp" or . == "supergpqa" or . == "mmlu-pro" or . == "systems-mc";

# grade($item; $code_ok; $dup): returns {prediction, correct, correct_logprob}.
# For MC items, correct_logprob is the log-probability of the gold option within the full vocabulary.
def grade($item; $code_ok; $dup):
  if $item.max_tokens == 0 then
    ($item.choices | length) as $n
    | (.logprobs) as $s
    | if ($s | length) != $n or ($s | map(finite) | all | not) then error("Invalid scores for \($item.id)")
      else
        ($s | max) as $m
        | (letters[:$n][($s | index($m))]) as $p
        | (letters[:$n] | index($item.expected)) as $gold
        | {prediction: $p, correct: ($p == $item.expected), correct_logprob: $s[$gold]}
      end
  else
    (.text | pystrip) as $text
    | if ($item.task | startswith("code-")) then {prediction: $text, correct: $code_ok, correct_logprob: null}
      elif $item.task == "tool-call" then
        {prediction: $text,
         correct: (if $dup then false else (try (($text | fromjson) == $item.expected) catch false) end),
         correct_logprob: null}
      else
        {prediction: $text,
         correct: (($text | normalized) as $n | $item.expected | map(normalized) | any(. == $n)),
         correct_logprob: null}
      end
  end;

# ---- statistics -----------------------------------------------------------

def group_stats:
  (map(select(.correct_logprob != null) | .correct_logprob)) as $lps
  | {
      correct: (map(select(.correct)) | length),
      items: length,
      accuracy: ((map(select(.correct)) | length) / length),
      mean_logprob: (if ($lps | length) > 0 then ($lps | add) / ($lps | length) else null end),
      seconds: (map(.seconds) | add)
    };

def summarize:
  (group_by(.task) | map({key: .[0].task, value: .}) | from_entries) as $g
  | ($g
     + (if (($g.enem // []) + ($g.poscomp // []) + ($g.supergpqa // []) + ($g["mmlu-pro"] // []) + ($g["systems-mc"] // [])) | length > 0
        then {mc: (($g.enem // []) + ($g.poscomp // []) + ($g.supergpqa // []) + ($g["mmlu-pro"] // []) + ($g["systems-mc"] // []))}
        else {} end)
     + (if (($g["code-odin"] // []) + ($g["code-c"] // []) + ($g["code-go"] // [])) | length > 0
        then {code: (($g["code-odin"] // []) + ($g["code-c"] // []) + ($g["code-go"] // []))}
        else {} end)
     + {total: .})
  | map_values(group_stats);

# Exact two-sided sign test (McNemar): p = min(1, 2 * sum_{k<=min} C(n,k) / 2^n).
def mcnemar($losses; $gains):
  ($losses + $gains) as $n
  | if $n == 0 then 1
    else
      ([$losses, $gains] | min) as $m
      | (reduce range(0; $m + 1) as $k ({t: pow(0.5; $n), s: 0};
          .s += .t | .t = .t * ($n - $k) / ($k + 1)) | .s) as $tail
      | [1, 2 * $tail] | min
    end;

# Deterministic LCG bootstrap CI (95% percentile interval) for paired differences.
def bootstrap_ci($diffs; $iters):
  ($diffs | length) as $n
  | if $n == 0 then null
    elif $n == 1 then [$diffs[0], $diffs[0]]
    else
      (reduce range(0; $iters) as $_ ({s: 123456789, out: []};
        (reduce range(0; $n) as $__ ({s: .s, sum: 0};
          ((.s * 1664525 + 1013904223) % 4294967296) as $ns
          | {s: $ns, sum: (.sum + $diffs[($ns % $n)])})) as $r
        | {s: $r.s, out: (.out + [$r.sum / $n])})
       | .out | sort) as $means
      | [$means[(($iters * 0.025) | floor)], $means[(($iters * 0.975) | floor)]]
    end;

def paired_diff($items; $previous; $boot_iters):
  [$items[] | select(.correct and ($previous[.id].correct | not)) | .id] as $gains
  | [$items[] | select(($previous[.id].correct) and (.correct | not)) | .id] as $losses
  | ([$items[] | (if .correct then 1 else 0 end) - (if $previous[.id].correct then 1 else 0 end)]) as $acc_d
  | ([$items[] | select(.correct_logprob != null and $previous[.id].correct_logprob != null)
      | .correct_logprob - $previous[.id].correct_logprob]) as $lp_d
  | mcnemar($losses | length; $gains | length) as $p
  | bootstrap_ci($acc_d; $boot_iters) as $acc_ci
  | bootstrap_ci($lp_d; $boot_iters) as $lp_ci
  | {
      items: ($items | length),
      right_to_wrong: $losses,
      wrong_to_right: $gains,
      delta: (($gains | length) - ($losses | length)) / ($items | length),
      delta_ci95: $acc_ci,
      mcnemar_p: $p,
      significant_acc: ($p < 0.05),
      mean_logprob_delta: (if ($lp_d | length) > 0 then ($lp_d | add) / ($lp_d | length) else null end),
      mean_logprob_ci95: $lp_ci,
      significant_logprob: (if $lp_ci != null then ($lp_ci[0] > 0 or $lp_ci[1] < 0) else null end)
    };
