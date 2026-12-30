# Stage 7: SHAP Explainability & Plain-Language Error Analysis

Model explained: **TF-IDF + Logistic Regression** (`checkpoints/tfidf_logreg.joblib`) on 10 high-confidence correct and 10 high-confidence wrong predictions from the cleaned WELFake test set (`reports/shap_explanations.json` and `reports/shap_report.html`).  
*(Run `python -m scripts.explain_shap --model deberta` after Colab GPU training to generate the same 20-example SHAP breakdown for `DeBERTa-v3-base`.)*

## What Drives Correct Predictions

- **Correct Real (`p_fake = 0.0003` to `0.0005`):** Strongest push toward `Real` comes from neutral journalistic attribution and weekday datelines (`friday`, `thursday`, `wednesday`, `tuesday`, `monday`, `said`, `mr`, `ms`, `reporters`, `news conference`), alongside policy/geographic terms (`britain`, `european union`, `catalan`, `north korea`).
- **Correct Fake (`p_fake = 0.9998` to `0.9999`):** Strongest push toward `Fake` comes from sensationalist clickbait cues (`breaking`, `bombshell`, `reveals`, `lies`, `watch`) and 2016 election blog date/topic artifacts (`2016`, `october`, `november`, `27 2016`, `hillary`, `fbi`, `wikileaks`).

## Why the Model Makes Mistakes (10 Wrong Predictions)

### 1. False Positives — Real Articles Flagged as Fake (`p_fake = 0.9284` to `0.9677`)
1. **Opinion & commentary style:** Real opinion pieces (`"Miracles Man: Metaxas..."`, `"Fox News built a f**ked-up Frankenstein..."`) use conversational, sarcastic, or first-person words (`just`, `actually`, `hilarious`, `ridiculous`, `today`), which look closer to partisan blogs than wire reporting.
2. **Topic/entity shortcuts:** Real reporting on the 2016 election, FBI, or Judicial Watch (`"Fitton: Judicial Watch Pursues James Comey Records"`, `"The big question about Hillary Clinton..."`, `"Trump's campaign just got support..."`) contains tokens (`watch`, `fbi`, `hillary`, `trump`, `november`, `2016`) that appear disproportionately in Fake articles. Notice `"Watch"` in `"Judicial Watch"` falsely triggers the same positive weight (`+0.7095`) as `"Watch [video]"`!

### 2. False Negatives — Fake Articles Flagged as Real (`p_fake = 0.0150` to `0.0344`)
1. **Wire-style prose inside Fake-labeled pages:** Several Fake entries quote or repost mainstream wire stories (e.g., `"Hillary Clinton enjoys solid lead in early voting: /Ipsos poll"`, `"WOW! THE WASHINGTON POST Publishes #RealNews Story..."`, `"SENATE PASSES USA FREEDOM ACT"`). Even when the headline is all-caps clickbait (`WOW!`, `OBAMA TAKES LEGALLY BINDING DRAFT...`), the body contains formal reporting cues (`said`, `friday`, `tuesday`, `said statement`, `percent`, `senate`, `militants`) that push `p_fake` down to `0.015–0.034`.
2. **Residual footer artifacts:** In `"Comment on A Colorado Ballot Measure..."`, a reposted reporter bio containing `"Follow ... on Twitter"` (`follow twitter`: `-0.1747`) pushed a Fake-labeled blog comment toward `Real`.

## Key Takeaway for Model Improvement & Serving
The classifier relies heavily on **writing style and corpus-era shortcuts** (reporting weekdays vs. sensationalist adjectives and October/November 2016 dates) rather than factual truth. That explains why it scores `94.85%` on WELFake yet breaks down on out-of-domain claims (LIAR) and on opinion pieces or quoted wire text.
