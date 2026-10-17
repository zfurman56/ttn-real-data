# Report 3 corpora: construction and validation

Built by `corpora.py` (numpy, one process, seed 20261017) into `data/corpora/<name>.npz` (`train`, `val`: uint8 ids in the original 73-symbol vocabulary; `meta`: JSON string). All statistics below are on the full train split. Word = maximal run of letters (an apostrophe between letters counts as a letter). Quote token = straight `"` or a curly UTF-8 quote (3 bytes, rare: ~10.8k each of open/close vs 803k straight).

MI columns: `MI sp` = I(byte before a single space; byte after it), `MI sp2` = same with the 2 bytes on each side, `MI let` = I(x[t-1]; x[t+1]) around a letter (control), `H(sp|3)/H(sp)` = how much of the 'next byte is a space' uncertainty remains given the previous 3 bytes. L1 = sum |unigram - original unigram|.

## Summary

| corpus | train bytes | val bytes | ids valid | L1 unigram | space rate | quote tok/byte | mean word len | MI sp | MI sp2 | MI let | H(sp\|3)/H(sp) | H(x\|prev) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 147,364,832 | 11,025,617 | True | 0.0000 | 0.1943 | 0.0056 | 3.81 | 0.578 | 1.465 | 0.665 | 0.334 | 3.296 |
| pairs_indep | 147,389,478 | 11,027,962 | True | 0.3204 | 0.1072 | 0.0000 | 3.66 | 0.167 | 0.739 | 0.630 | 0.505 | 3.326 |
| pairs_rep50 | 147,360,918 | 11,028,242 | True | 0.3204 | 0.1073 | 0.0000 | 3.66 | 0.348 | 1.748 | 0.630 | 0.504 | 3.326 |
| pairs_rep100 | 147,395,764 | 11,017,054 | True | 0.3205 | 0.1072 | 0.0000 | 3.66 | 0.843 | 4.065 | 0.630 | 0.505 | 3.326 |
| pairs_indep0 | 147,363,556 | 11,027,550 | True | 0.3204 | 0.1073 | 0.0000 | 3.66 | 0.000 | 0.002 | 0.630 | 0.504 | 3.326 |
| quote_strip | 146,504,662 | 10,961,780 | True | 0.0118 | 0.1955 | 0.0000 | 3.81 | 0.556 | 1.432 | 0.663 | 0.329 | 3.287 |
| quote_onesym | 147,364,832 | 11,025,617 | True | 0.0054 | 0.1943 | 0.0029 | 3.81 | 0.578 | 1.465 | 0.665 | 0.334 | 3.291 |
| quote_shuffle | 147,364,832 | 11,025,617 | True | 0.0000 | 0.1943 | 0.0056 | 3.75 | 0.549 | 1.420 | 0.656 | 0.336 | 3.325 |
| quote_shuffle_wb | 147,364,832 | 11,025,617 | True | 0.0000 | 0.1943 | 0.0056 | 3.81 | 0.540 | 1.416 | 0.663 | 0.337 | 3.317 |
| space_random | 147,364,832 | 11,025,617 | True | 0.0000 | 0.1943 | 0.0055 | 3.63 | 0.982 | 2.520 | 0.224 | 0.903 | 3.733 |
| word_shuffle | 147,364,832 | 11,025,617 | True | 0.0000 | 0.1943 | 0.0056 | 3.81 | 0.059 | 0.173 | 0.640 | 0.375 | 3.329 |
| freq_swap | 147,364,832 | 11,025,617 | True | 0.3029 | 0.1943 | 0.0056 | 3.81 | 0.578 | 1.465 | 0.665 | 0.334 | 3.296 |

Word-length distribution (fraction of words with 1..12, 13+ letters):

| corpus | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13+ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |
| pairs_indep | 0.042 | 0.129 | 0.351 | 0.243 | 0.115 | 0.075 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pairs_rep50 | 0.042 | 0.129 | 0.351 | 0.243 | 0.115 | 0.074 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pairs_rep100 | 0.042 | 0.129 | 0.351 | 0.243 | 0.115 | 0.075 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| pairs_indep0 | 0.042 | 0.129 | 0.352 | 0.243 | 0.115 | 0.074 | 0.045 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| quote_strip | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |
| quote_onesym | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |
| quote_shuffle | 0.051 | 0.132 | 0.337 | 0.230 | 0.109 | 0.070 | 0.042 | 0.016 | 0.007 | 0.003 | 0.001 | 0.000 | 0.000 |
| quote_shuffle_wb | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |
| space_random | 0.272 | 0.199 | 0.147 | 0.106 | 0.076 | 0.056 | 0.040 | 0.029 | 0.021 | 0.015 | 0.011 | 0.008 | 0.020 |
| word_shuffle | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |
| freq_swap | 0.041 | 0.125 | 0.340 | 0.235 | 0.112 | 0.073 | 0.044 | 0.017 | 0.008 | 0.003 | 0.001 | 0.000 | 0.000 |

Largest unigram changes vs original (symbol: original% -> corpus%):

- **pairs_indep**: `'\n'` 0.416->10.725, `' '` 19.435->10.725, `'.'` 2.015->0.000, `'t'` 6.353->7.586, `','` 1.093->0.000
- **pairs_rep50**: `'\n'` 0.416->10.727, `' '` 19.435->10.727, `'.'` 2.015->0.000, `'t'` 6.353->7.585, `','` 1.093->0.000
- **pairs_rep100**: `'\n'` 0.416->10.724, `' '` 19.435->10.724, `'.'` 2.015->0.000, `'t'` 6.353->7.582, `','` 1.093->0.000
- **pairs_indep0**: `'\n'` 0.416->10.727, `' '` 19.435->10.727, `'.'` 2.015->0.000, `'t'` 6.353->7.583, `','` 1.093->0.000
- **quote_strip**: `'"'` 0.545->0.000, `' '` 19.435->19.554, `'e'` 9.334->9.388, `'a'` 6.865->6.905, `'t'` 6.353->6.391
- **quote_onesym**: `'"'` 0.545->0.272, `'\x93'` 0.000->0.272, `'<unk>'` 0.001->0.001, `'<eos>'` 0.124->0.124, `'k'` 0.921->0.921
- **quote_shuffle**: `'<eos>'` 0.124->0.124, `'k'` 0.921->0.921, `'j'` 0.076->0.076, `'i'` 4.320->4.320, `'h'` 4.822->4.822
- **quote_shuffle_wb**: `'<eos>'` 0.124->0.124, `'k'` 0.921->0.921, `'j'` 0.076->0.076, `'i'` 4.320->4.320, `'h'` 4.822->4.822
- **space_random**: `'<eos>'` 0.124->0.124, `'k'` 0.921->0.921, `'j'` 0.076->0.076, `'i'` 4.320->4.320, `'h'` 4.822->4.822
- **word_shuffle**: `'<eos>'` 0.124->0.124, `'k'` 0.921->0.921, `'j'` 0.076->0.076, `'i'` 4.320->4.320, `'h'` 4.822->4.822
- **freq_swap**: `'k'` 0.921->9.334, `'e'` 9.334->0.921, `'v'` 0.536->6.353, `'t'` 6.353->0.536, `'V'` 0.002->0.912

## Targeted statistics

### Pair corpora (cross-space utility)

| corpus | n_pairs | mean_line_len | frac_second_equals_first | mi_len1_len2 | h_firstbyte2 | mi_word1_firstbyte2 | MI sp | MI sp2 |
|---|---|---|---|---|---|---|---|---|
| pairs_indep | 15,807,314 | 9.3241 | 0.0793 | 2.4392 | 3.9614 | 0.4196 | 0.1672 | 0.7391 |
| pairs_rep50 | 15,807,314 | 9.3223 | 0.5396 | 2.4390 | 3.9616 | 1.4561 | 0.3476 | 1.7485 |
| pairs_rep100 | 15,807,314 | 9.3245 | 1.0000 | 2.4389 | 3.9621 | 3.9621 | 0.8434 | 4.0646 |
| pairs_indep0 | 15,807,314 | 9.3225 | 0.0129 | 0.0000 | 3.9618 | 0.0046 | 0.0000 | 0.0022 |

### Quote corpora

`inside` = parity of quote tokens seen so far in the story. `mi_inside_next_given_prev` = I(inside; x[t] | x[t-1]) over positions t with x[t], x[t-1] not quotes, in stories containing quotes: the information 'inside quotes' carries about the next byte beyond the previous byte. `h_next_given_qsym` = H(byte after a quote | which quote symbol: '"' or '\x93'); compare with `h_next_any_quote` (symbol identity ignored).

| corpus | frac_stories_with_quotes | frac_inside | mi_inside_next | mi_inside_next_given_prev | count_straight | count_x93 | h_next_any_quote | h_next_given_qsym | h_prev_given_qsym |
|---|---|---|---|---|---|---|---|---|---|
| original | 0.6786 | 0.1720 | 0.0190 | 0.0503 | 802,840 | 409 | 3.4703 | 3.4694 | 2.3839 |
| quote_strip | 0.0000 | - | 0.0000 | 0.0000 | 0 | 409 | 0.0940 | 0.0940 | 0.0000 |
| quote_onesym | 0.6786 | 0.1720 | 0.0190 | 0.0503 | 401,499 | 401,341 | 3.4712 | 2.4735 | 1.3881 |
| quote_shuffle | 0.6786 | 0.4209 | 0.0003 | 0.0021 | 802,840 | 409 | 4.4206 | 4.4194 | 4.4195 |
| quote_shuffle_wb | 0.6786 | 0.4216 | 0.0003 | 0.0021 | 802,840 | 409 | 3.2706 | 3.2701 | 2.9913 |

quote_onesym open/close labelling: 99.90% of straight quotes sit in paragraphs with an even quote count (labelled by parity); the context rule used for the rest agrees with parity on 99.96% of the even-paragraph quotes.

### Spaces / words / frequency

- space_random: targeted stat is `H(sp|3)/H(sp)` (1.0 = spaces unpredictable from the previous 3 bytes) and `MI sp` (bytes on both sides of a space were adjacent original bytes, so this rises towards `MI let`-like values instead of dropping).
- word_shuffle: word multiset per sentence, word lengths and within-word bytes are exactly preserved (identical unigram and word-length histogram); `MI sp`/`MI sp2` show the cross-word dependence removed (what remains is the punctuation skeleton and capitalisation).
- freq_swap: a bijection, so every conditional entropy is unchanged (`H(x|prev)` identical) while the unigram of t/v and e/k (and T/V, E/K) is exchanged.

## Notes and deviations

- **Sizes.** Edited corpora keep the original train/val sizes exactly (quote_strip is 0.6% shorter: quotes removed). Pair corpora are generated to the same byte budget (147.4M / 11.0M bytes; 15.8M train pairs; train and val pairs are drawn with different seeds from the same train-word inventory).
- **Pair corpora are matched to each other, not to TinyStories.** Lines are `w1 w2\n` (lowercased words of <= 7 symbols with train count >= 50, 4,173 words, sampled by token frequency; no punctuation, so the longest line is 16 bytes). Hence the large unigram L1 vs the original (space and newline 10.7% each, no punctuation or capitals). Across the four conditions the unigram, word-length histogram and per-position word marginals agree to sampling noise. In `pairs_indep` w2 is drawn within the length stratum of w1 (so it differs from rep50/rep100 only in identity, not length); it therefore keeps I(len1;len2) = 2.44 bits and 0.42 bits of I(w1; first byte of w2). `pairs_indep0` (fully independent) is the zero-utility control. Plug-in MI bias for the word table is ~0.005 bits (pairs_indep0 value).
- **quote_onesym was changed** (as anticipated in the brief): TinyStories already writes open and close with the same straight `"`, so close quotes were relabelled to the rarest symbol `\x93`; its 409 original occurrences (en-dash tails) became `<unk>`. Curly quotes (already distinct) untouched. Effect: H(next byte | quote symbol) drops 3.47 -> 2.47 bits, H(prev | symbol) 2.38 -> 1.39 bits.
- **quote_strip**: collapse rule documented above; double-space rate essentially unchanged (4.1e-6 -> 4.6e-6), quote mass spread over the other symbols (+0.6% relative).
- **quote_shuffle** puts quotes inside words (uniform gaps, as specified), which splits ~1% of words (1-letter fraction 0.041 -> 0.051) and makes the quote byte locally unpredictable. `quote_shuffle_wb` (quotes next to a random space) is the extra control that keeps quotes at word boundaries. Both reduce I(inside; next | prev) from 0.050 to 0.002 bits; the residual is most likely story position (parity is 0 before the first quote, and story openings are formulaic).
- **space_random**: spaces are placed at distinct gaps, so a space is never followed by a space; that is why H(sp|3)/H(sp) is 0.90 rather than 1.0. `MI sp` rises (0.58 -> 0.98) because the bytes on both sides of a random space were adjacent in the original text.
- **word_shuffle** keeps capitalisation with the word (a capitalised sentence-initial word moves mid-sentence), so case no longer marks sentence starts reliably.

## Corpora

### pairs_indep

lines 'w1 w2\n'; w2 drawn independently of w1 from the word distribution restricted to len(w1) (length stratum), so w1 tells only len(w2)

params: `{"seed": 20261017, "mode": "indep", "inventory_min_count": 50, "max_word_len": 7, "n_inventory": 4173, "lowercased": true, "target_bytes": "same as original split"}`; build 37.2 s

Samples (train):

```

named angry
the the
fly had
meowed coming
record little
hot the
the out
remove dreams
go at
look like
of be
apples that's
he to
said what
dog fun
from exam
the
```
```
ish
spikes always
too her
the jug
very upon
and you
her toy
was tim
day bad
soft they
owl her
he he
happy truck
what what
she new
and and
card were
take they
kn
```
```
h escape
i a
now too
max and
big for
new tom
park lady
fridge kicked
rest said
with said
all the
be it
they wear
sam the
mister bird's
dared leave
so at
felt go
```

### pairs_rep50

as pairs_indep, but with prob 0.5 w2 = w1

params: `{"seed": 20261017, "mode": "rep50", "inventory_min_count": 50, "max_word_len": 7, "n_inventory": 4173, "lowercased": true, "target_bytes": "same as original split"}`; build 29.2 s

Samples (train):

```
d rained
a a
plant plant
the the
rainbow playing
it's make
bear into
seemed seemed
of of
her her
sand soon
after makes
as as
the the
the the
she she
up up
fast 
```
```
fearful playing
and and
tree ball
he he
his his
in to
the the
he to
them more
time time
flew more
the hid
river river
group novel
can the
very with
soft soft
so
```
```
did
can can
was was
arrow arrow
they they
that that
to to
it to
naughty rocking
for his
to to
are are
see see
lily lily
mom mom
all the
and saw
garden garden
an
```

### pairs_rep100

as pairs_indep, but always w2 = w1

params: `{"seed": 20261017, "mode": "rep100", "inventory_min_count": 50, "max_word_len": 7, "n_inventory": 4173, "lowercased": true, "target_bytes": "same as original split"}`; build 29.2 s

Samples (train):

```

lily lily
down down
said said
with with
snowman snowman
clever clever
balloon balloon
your your
skip skip
upon upon
the the
yellow yellow
bath bath
there there
```
```
ried
tim tim
had had
the the
would would
would would
the the
took took
to to
friend friend
walking walking
you you
the the
two two
was was
back back
to to
asked
```
```
ood
back back
people people
it it
and and
went went
the the
to to
from from
to to
bird bird
zipping zipping
day day
walk walk
picture picture
dad dad
with with

```

### pairs_indep0

extra control: w2 fully independent of w1 (lengths independent too): zero cross-space utility

params: `{"seed": 20261017, "mode": "free", "inventory_min_count": 50, "max_word_len": 7, "n_inventory": 4173, "lowercased": true, "target_bytes": "same as original split"}`; build 27.6 s

Samples (train):

```
and
give all
very up
red was
that and
we he
it soon
girl him
he was
happy eat
playing rocket
the we
became and
looking toy
his this
until had
fun jane
the green
```
```
e
way broken
playing big
day for
pulled car
the will
worked family
was a
put old
true the
polite want
and her
sky dog
house got
was she
smelled pupil
they to
th
```
```
and
she after
loved they
friends not
was bob
there tim
a said
face see
away tiptoed
wanted and
sam he
nice named
where road
lila bird
and popular
the fast
smart
```

### quote_strip

Every quote token -> one space; a created space is dropped when it touches an existing space, newline, <eos>, the story start, or another created space (so no new double spaces appear).

params: `{"seed": 20261017}`; build 30.9 s

Samples (train):

```
se and mouth. She had to hold it there for a few seconds. 
Sure enough, when Sarah held it, she sneezed. Sarah's mom explained that it was the test to make sure she felt better. 
And it worked! Sarah smiled, no longer tickled in the nose. She went back to playing with her toys and never felt the sneeze again.<eos>
Once upon a time, there was an enormous house. In
```
```
t you. The spikes are sharp. They are for protection. Mia explained.
Then how do we play with it? Ben wondered.
We can perform for it! Mia said, excited. We can sing and dance and make it happy.
Okay, let's do that! Ben agreed.
They went near the cactus, but not too close. They started to sing a song they learned at school. They clapped their hands and moved
```
```
bigger and prettier than their old one. But the new doll house is broken. Some of the rooms, furniture, and dolls are broken too.
Anna and Ben are sad. They say, Oh no, our new doll house is broken. We were so excited to play with it. Now we can't.
The lady is sorry. She says, I am so sorry, kids. I didn't mean to break your new doll house. It was an acciden
```

### quote_onesym

TinyStories already uses ONE straight-quote symbol for open and close (curly quotes are rare and already distinct), so instead make open/close distinguishable: close '"' -> the rarest vocab symbol '\x93' (409 train occurrences, the tail of the UTF-8 en dash), whose own original occurrences become <unk>.

params: `{"seed": 20261017, "frac_even_paragraph_quotes": 0.9990159932240547, "context_rule_agrees_with_parity": 0.9996259584813915}`; build 31.8 s

Samples (train):

```
gain.<eos>
One day Timothy was really hungry. His tummy was grumbling and he wanted something to eat. He demanded to his mom that he wanted a sausage.
His mom was happy to help and so she went to the kitchen. She held up two sausages for him to choose from. The first one was big and chunky, the other one was much smaller and looked light.
Timothy pointed to the l
```
```
e coming from behind a big tree.
"Hello? Come out! I'm not scared of you!\x93 John shouted.
Suddenly, the man behind the tree stepped out and pointed a pistol at John. John was so scared he started to cry again.
The man said, "If you want to stay alive, you'd better be quiet.\x93
John was so scared he couldn't move. The man then shot the pistol and John was gone.<eos>

```
```
arrying a lot of boxes. The truck stops in front of their house. A lady comes out of the truck. She has a clipboard and a pen.
The lady knocks on the door. Anna and Ben's mom opens the door. The lady says, "Hello, I am here to deliver some boxes for you. Where do you want me to put them?\x93
Anna and Ben's mom says, "Thank you, you can put them in the garage. P
```

### quote_shuffle

Remove all quote tokens of a story and re-insert the same tokens (same kinds, random order) at uniformly random byte gaps of that story (without replacement).

params: `{"seed": 20261017}`; build 38.3 s

Samples (train):

```
gain.<eos>
One day Timothy was really hungry. His tummy was grumbling and he wanted something to eat. He demanded to his mom that he wanted a sausage.
His mom was happy to help and so she went to the kitchen. She h"eld up two sausages for him to choose from. The first one was big and chunky, the other one was much smaller and looked light.
Timothy pointed to the 
```
```
e comi"ng from" behind a big tree.
Hello? Come out! I'm not scared of you! John shouted.
Suddenly, the man behind the tree stepped out and pointed a pistol at John. John was so scared he started to cry again.
The man said, If you want to stay alive, you'd better be quiet.
John was so sc"ared h"e couldn't move. The man then shot the pistol and John was gone.<eos>

```
```
is carrying a lot of boxes. The truck stops in front of their house. A lady comes out of the truck. She has a clipboard and a pen.
The" lady knocks on the door. Anna and Ben's mom opens the door. The lad"y says, Hello, I am here to deliver some boxes for you. Where do you want me to put them?
Anna and Ben's mom says, Thank you, you can put them in the garage
```

### quote_shuffle_wb

Extra control: like quote_shuffle but each quote lands right before or right after a random space of the same story, so quotes stay at word boundaries but 'inside quotes' is uninformative.

params: `{"seed": 20261017}`; build 39.5 s

Samples (train):

```
gain.<eos>
One day Timothy was really hungry. His tummy was grumbling and he wanted "something to eat. He demanded to his mom that he wanted a sausage.
His mom was happy to help and so she went to the kitchen. She held up two sausages for him to choose from. The first one was big and chunky, the other one was much smaller and looked light.
Timothy pointed to the 
```
```
ice coming from behind a big tree.
Hello? Come out! I'm not scared of you! John shouted.
Suddenly, the man behind the tree stepped out and pointed a pistol at John. John was so scared he started to cry again.
The man said, If you want to stay alive, you'd better be" quiet.
John was so scared he couldn't move." The man then shot the pistol and John was gone.<eos>

```
```
s carrying a lot of boxes. The truck stops "in front of their house. A lady comes out of the truck. She has "a clipboard and a" pen.
The lady knocks on the door. Anna and Ben's mom opens "the door. The lady says, "Hello, I am here to deliver some boxes for you. Where do you want me to put them?
Anna and Ben's mom says, Thank you, you can put them in the gara
```

### space_random

Remove all spaces; re-insert the story's space count at distinct random gaps between adjacent non-space bytes of that story. Newlines, punctuation, quotes and <eos> stay in order.

params: `{"seed": 20261017}`; build 24.2 s

Samples (train):

```
 ain.<eos>
O nedayTi mothyw a srea l ly hungry.His tummyw asg rumb lin gand he wantedsomething toe at.Hedemand edtoh ismom tha the wan teda sausage.
H ismomwasha ppyt ohelpan dsoshe w enttotheki t ch e n.Sh ehelduptw os ausa g e sforhi mtoch oose from .T h e f ir s tone w a s b ig and chunky,t heoth erone w asmuchs mall er andlo okedlig ht .
T imothypo intedtot h
```
```
o ic e comingfrombeh inda big tree.
"He llo?Comeout!I 'mnots caredofyou!"Johnshoute d.
Su ddenly,t heman beh in dthetrees t eppedoutand pointedapist ola tJohn.John wasso sca redhesta rte dtocrya gain .
Themansaid,"I fyo uwantt o sta y a live,you'dbe tt e r b eq uiet ."
Joh nwas sos c ared h ecou ldn'tmove.T he m an t h ens ho tthepi s to lan dJohnwasg o ne.<eos>

```
```
s carr yi ngal ot ofboxes . Thet ru ckstop si nf ron toft hei rho use . Al ady c omesoutofthetruck.She hasa clipbo ardan d a pen.
 Theladykno ckson t hedoor. Anna a n dBen 'sm om ope ns thedo o r.Thelad y sa ys,"He l lo,I a m he r etodelive r s omeboxesforyou. Wh er ed oyouw an tmetoputt h em?"
A nna a ndB en'smomsays," Thankyo u,youcan p utth emi nthegarage
```

### word_shuffle

Within each sentence (ended by . ! ? newline or <eos>), permute the words among the word slots; every non-word byte (spaces, punctuation, quotes, newlines) stays where it was.

params: `{"seed": 20261017}`; build 41.5 s

Samples (train):

```
rned.<eos>
Timothy day really hungry One was. to His wanted eat grumbling and was he tummy something. He to his a demanded mom sausage that he wanted.
to went His so and mom happy to the she kitchen help was. up held She sausages two choose from for him to. the big much one one looked other, and first was smaller and chunky light was The.
Timothy the shouted ligh
```
```
 heard John coming behind voice.
"Hello? out Come! scared of I'm you not!" John shouted.
the, pistol Suddenly at out and pointed stepped the man John behind a tree. again cry to was he John so scared started.
want said alive, "be The you better man quiet, to you'd stay If."
so scared couldn't he was move John. was then gone the and The shot pistol John man.<eos>

```
```
 a The of boxes lot is. stops house The in of front truck their. lady the truck comes out A of. a has pen She a and clipboard.
door on knocks the The lady. the mom door and Ben's opens Anna. lady I Hello, "some, to deliver boxes for you says here am The. do me them you to Where want put?"
and Anna mom Ben's in, "put says, can you the them you Thank garage. o
```

### freq_swap

consistent bijection t<->v, T<->V, e<->k, E<->K applied everywhere (frequent letter takes a rare letter's role and vice versa; all conditional structure preserved)

params: `{"seed": 20261017}`; build 18.6 s

Samples (train):

```
gain.<eos>
Onk day Vimovhy was rkally hungry. His vummy was grumbling and hk wanvkd somkvhing vo kav. Hk dkmandkd vo his mom vhav hk wanvkd a sausagk.
His mom was happy vo hklp and so shk wknv vo vhk eivchkn. Shk hkld up vwo sausagks for him vo choosk from. Vhk firsv onk was big and chuney, vhk ovhkr onk was much smallkr and looekd lighv.
Vimovhy poinvkd vo vhk l
```
```
k coming from bkhind a big vrkk.
"Hkllo? Comk ouv! I'm nov scarkd of you!" John shouvkd.
Suddknly, vhk man bkhind vhk vrkk svkppkd ouv and poinvkd a pisvol av John. John was so scarkd hk svarvkd vo cry again.
Vhk man said, "If you wanv vo svay alitk, you'd bkvvkr bk quikv."
John was so scarkd hk couldn'v motk. Vhk man vhkn shov vhk pisvol and John was gonk.<eos>

```
```
arrying a lov of boxks. Vhk vruce svops in fronv of vhkir housk. A lady comks ouv of vhk vruce. Shk has a clipboard and a pkn.
Vhk lady enoces on vhk door. Anna and Bkn's mom opkns vhk door. Vhk lady says, "Hkllo, I am hkrk vo dklitkr somk boxks for you. Whkrk do you wanv mk vo puv vhkm?"
Anna and Bkn's mom says, "Vhane you, you can puv vhkm in vhk garagk. P
```

