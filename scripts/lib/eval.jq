# jq library for scripts/eval: item construction, grading and report statistics.
# Behaviour follows the original task_eval.py; scripts/eval --self-test pins it.

def letters: ["A", "B", "C", "D", "E"];

# Python str.strip() on whitespace.
def pystrip: gsub("^\\s+|\\s+$"; "");

# Python json.dumps(value, ensure_ascii=False, sort_keys=True) rendering.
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
    else {id, prompt: ($prompt + "\nResposta:"), choices: [letters[] | " " + .]} end;

# Replaces [[placeholder]] markers with the row descriptions in order. null on a count mismatch.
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

# texts = [question, A..E choices]; fails like the original on malformed items.
def choice_item($dataset; $id; $texts; $expected):
  if ($texts | length) != 6 or ($texts | map(pystrip | length == 0) | any) or ((letters | index($expected)) == null)
  then error("Invalid selected item \($id)")
  elif ($texts | map(test("<\\||</?think>")) | any) then error("Unexpected chat delimiter in \($id)")
  else
    ($texts[0]) as $question
    | ([range(0; 5) as $k | "\(letters[$k]))" + " " + ($texts[$k + 1] | pystrip)] | join("\n")) as $options
    | item($id; $dataset;
        "Responda somente com a letra da alternativa correta.\n\n" + ($question | pystrip) + "\n\n" + $options;
        $expected; 0)
  end;

def needle_item($size; $rows):
  def lt($n): [2, 1, 0 | (($n / pow(26; .) | floor) % 26 + 97) | [.] | implode] | join(" ");
  [range(0; $rows) | [lt(. * 271 + 132), lt(. * 463 + 183)]] as $records
  | $records[($rows * 3 / 8 | floor)] as [$key, $answer]
  | ($records | map("record \(.[0]): code \(.[1])") | join("\n")) as $entries
  | item("needle/\($size)"; "needle-\($size)";
      "Read the catalog below and look up the code for record \"\($key)\".\n\n\($entries)\n\nWhat is the code for record \"\($key)\"? Return only the three code letters separated by spaces.";
      [$answer]; 20);

def generation_items($quick):
  item("arithmetic/1"; "arithmetic"; "Calcule 47 × 19 − 38. Responda apenas com o número."; ["855"]; 12),
  item("factual/pt"; "factual"; "Qual é a capital da Austrália? Responda apenas com o nome da cidade."; ["Camberra", "Canberra"]; 12),
  (if $quick then empty else
    item("arithmetic/2"; "arithmetic"; "What is (144 − 36) ÷ 9 + 17 × 3? Answer with only the number."; ["63"]; 12),
    item("factual/en"; "factual"; "Which chemical element has the symbol W? Answer with its name only."; ["tungsten", "wolfram"]; 12)
  end),
  item("tool-call/1"; "tool-call";
    "Return only a JSON object with keys \"name\" and \"arguments\". Call the tool \"lookup_weather\" for the city \"Recife\" in \"celsius\". The arguments object has keys \"city\" and \"unit\".";
    {name: "lookup_weather", arguments: {city: "Recife", unit: "celsius"}}; 48),
  item("python/1"; "python";
    "Write only Python code for stable_unique(items). Given a list of integers, return a list of the distinct integers in order of first appearance. Do not print anything.";
    null; 96),
  (if $quick then empty else needle_item("8k"; 813) end);

# Multiple-choice items. $enem: {"enem/<exam>/<id>": row}; $poscomp: {id: row}; $selection as in testdata/eval/selection.json.
def multiple_choice_items($enem; $poscomp; $selection; $quick):
  (($selection.enem[] | if $quick then .[:1] else . end | .[]) as $id
   | ($enem[$id] // error("Unknown ENEM item \($id)")) as $row
   | ($row | enem_text) as $texts
   | if $texts == null then error("Cannot render image descriptions for \($id)")
     else choice_item("enem"; $id; $texts; $row.label) end),
  (($selection.poscomp[] | if $quick then .[:1] else . end | .[]) as $id
   | ($poscomp[$id] // error("Unknown POSCOMP item \($id)")) as $row
   | choice_item("poscomp"; "poscomp/\($id)";
       [$row.question] + [range(0; 5) as $k | $row.alternatives[$k] | ltrimstr("\(letters[$k])) ")];
       $row.answer));

# ---- grading --------------------------------------------------------------

# Approximation of NFKC + casefold for the short answers we grade: fullwidth ASCII forms are folded
# to ASCII, ASCII is lowercased, whitespace is stripped and one trailing dot is removed.
def normalized:
  explode | map(if . >= 65281 and . <= 65374 then . - 65248 elif . == 12288 or . == 160 then 32 else . end) | implode
  | ascii_downcase | pystrip | if endswith(".") then .[:-1] else . end;

# Given the leaf paths of `jq --stream` events for a JSON text, true when one path repeats or prefixes another,
# i.e. the text repeats an object key (jq's parser silently keeps the last value, the original rejected it).
def stream_has_duplicates:
  . as $paths
  | ($paths | length) as $n
  | any(range(0; $n) as $i | range(0; $n) as $j
        | select($i != $j) | ($paths[$i] | length) as $l
        | select($l <= ($paths[$j] | length) and $paths[$j][:$l] == $paths[$i]); true);

def finite: type == "number" and (isinfinite | not) and (isnan | not);

# grade($item; $python_ok; $dup): .  is the engine response; returns {prediction, correct}. $python_ok is the
# sandbox verdict for python items and $dup says whether a tool-call text repeats an object key; both are
# computed by the caller because they need the sandbox and the streaming parser.
def grade($item; $python_ok; $dup):
  if $item.max_tokens == 0 then
    (.logprobs) as $s
    | if ($s | length) != 5 or ($s | map(finite) | all | not) then error("Invalid scores for \($item.id)")
      else ($s | max) as $m | (letters[($s | index($m))]) as $p | {prediction: $p, correct: ($p == $item.expected)} end
  else
    (.text | pystrip) as $text
    | if $item.task == "python" then {prediction: $text, correct: $python_ok}
      elif $item.task == "tool-call" then
        {prediction: $text, correct: (if $dup then false else (try (($text | fromjson) == $item.expected) catch false) end)}
      else {prediction: $text, correct: (($text | normalized) as $n | $item.expected | map(normalized) | any(. == $n))} end
  end;

# ---- statistics -----------------------------------------------------------

def summarize:
  (group_by(.task) | map({key: .[0].task, value: .}) | from_entries) as $g
  | ($g + {exams: (($g.enem // []) + ($g.poscomp // [])), total: .})
  | map_values({correct: (map(select(.correct)) | length), items: length,
                accuracy: ((map(select(.correct)) | length) / length), seconds: (map(.seconds) | add)});

# Exact two-sided sign test (McNemar) tail in doubles: p = min(1, 2 * sum_{k<=min} C(n,k) / 2^n).
def mcnemar($losses; $gains):
  ($losses + $gains) as $n
  | ([$losses, $gains] | min) as $m
  | (reduce range(0; $m + 1) as $k ({t: pow(0.5; $n), s: 0};
      .s += .t | .t = .t * ($n - $k) / ($k + 1)) | .s) as $tail
  | [1, 2 * $tail] | min;

def paired_diff($items; $previous):
  [$items[] | select(.correct and ($previous[.id].correct | not)) | .id] as $gains
  | [$items[] | select(($previous[.id].correct) and (.correct | not)) | .id] as $losses
  | {right_to_wrong: $losses, wrong_to_right: $gains,
     delta: (($gains | length) - ($losses | length)) / ($items | length),
     mcnemar_p: mcnemar($losses | length; $gains | length)};
