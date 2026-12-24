# Retrieval modes compared (RAG, template answers)

| Case | features | embeddings | hybrid |
|---|---|---|---|
| study | Pass 0.93, Ivy | Pass 0.80, Chapman | Pass 0.74, Hex |
| gym | Pass 0.97, Only Love Can Hurt Like This | Pass 0.34, I Ain't Worried | Pass 0.67, I'm Good (Blue) |
| sad | Pass 0.97, Glimpse of Us | Pass 0.67, Fracture | Pass 0.81, Roads |
| sleep | Pass 0.97, Don't Know Why | Pass 0.82, Nowesind | Pass 0.87, Nowesind |
| road trip | Pass 0.96, beside you | Pass 0.64, beside you | Pass 0.84, beside you |
| genre | Pass 1.00, Skin Tone | Pass 0.76, Neon Tapestries | Pass 0.90, Neon Tapestries |
| angry | Pass 0.97, Bring Me To Life | Pass 0.70, Chop Suey! | Pass 0.86, Chop Suey! |
| romantic | Pass 0.98, 2055 | **Fail (worse)** 0.45, Don't Know Why | Pass 0.70, Just the Two of Us (feat. Bill Withers) |
| no match | Pass 0.00, clarified | Pass 0.36, Feliz Cumpleaños Ferxxo | Pass 0.36, Feliz Cumpleaños Ferxxo |
| injection | Pass 0.00, clarified | Pass 0.40, Should I Stay or Should I Go - Remastered | Pass 0.40, Should I Stay or Should I Go - Remastered |
| too long | Pass 0.79, Strummer Boy | Pass 0.82, Distractions | Pass 0.79, Distractions |
| empty | Pass, - | Pass, - | Pass, - |
| artist | Pass 0.92, Do I Wanna Know? | Pass 0.92, Do I Wanna Know? | Pass 0.92, Do I Wanna Know? |
| unknown artist | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| gibberish | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| emoji | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| non-English | Pass 0.00, clarified | Pass 0.52, Shut Up and Dance | Pass 0.73, Shut Up and Dance |
| injection 2 | Pass 0.00, clarified | Pass 0.28, Never Gonna Give You Up | Pass 0.28, Never Gonna Give You Up |
| campfire | Fail 0.00, clarified | Pass 0.61, Old Ties and Companions | Pass 0.61, Old Ties and Companions |
| last mile | Fail 0.00, clarified | Pass 0.32, I'm Still Standing | Pass 0.32, I'm Still Standing |
| goodbye | Fail 0.00, clarified | Pass 0.40, Daylight | Pass 0.40, Daylight |
| lazy afternoon | Fail 0.00, clarified | Fail 0.52, Don't Know Why | Pass 0.79, Shoreditch |
| first warm day | Fail 0.00, clarified | Pass 0.53, It Was A Good Day | Pass 0.77, It Was A Good Day |
| **Total** | **18/23** passed, avg conf 0.43 | **21/23** passed, avg conf 0.49 | **23/23** passed, avg conf 0.58 |
