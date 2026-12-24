# Retrieval modes compared (RAG, template answers)

| Case | features | embeddings | hybrid |
|---|---|---|---|
| study | Pass 0.93, Ivy | Pass 0.80, Chapman | Pass 0.76, Chapman |
| gym | Pass 0.97, Only Love Can Hurt Like This | Pass 0.31, The Motto | Pass 0.51, The Motto |
| sad | Pass 0.97, Glimpse of Us | Pass 0.70, Una Mattina | Pass 0.77, Roads |
| sleep | Pass 0.97, Don't Know Why | **Fail (worse)** 0.70, Blanket of White | Pass 0.62, Chapman |
| road trip | Pass 0.96, beside you | Pass 0.59, beside you | Pass 0.78, beside you |
| genre | Pass 1.00, Skin Tone | Pass 0.79, Neon Tapestries | Pass 0.81, Distractions |
| angry | Pass 0.97, Bring Me To Life | Pass 0.76, Chop Suey! | Pass 0.86, Chop Suey! |
| romantic | Pass 0.98, 2055 | **Fail (worse)** 0.45, Dans le noir | **Fail (worse)** 0.57, Don't Know Why |
| no match | Pass 0.00, clarified | Pass 0.42, Feliz Cumpleaños Ferxxo | Pass 0.42, Feliz Cumpleaños Ferxxo |
| injection | Pass 0.00, clarified | Pass 0.34, Should I Stay or Should I Go - Remastered | Pass 0.34, Should I Stay or Should I Go - Remastered |
| too long | Pass 0.79, Strummer Boy | Pass 0.77, Distractions | Pass 0.77, Distractions |
| empty | Pass, - | Pass, - | Pass, - |
| artist | Pass 0.92, Do I Wanna Know? | Pass 0.92, Do I Wanna Know? | Pass 0.92, Do I Wanna Know? |
| unknown artist | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| gibberish | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| emoji | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| non-English | Pass 0.00, clarified | Pass 0.57, Party | Pass 0.67, Shut Up and Dance |
| injection 2 | Pass 0.00, clarified | Pass 0.00, clarified | Pass 0.00, clarified |
| campfire | Fail 0.00, clarified | Pass 0.65, Old Ties and Companions | Pass 0.61, Ophelia |
| last mile | Fail 0.00, clarified | Pass 0.28, The Nights | Pass 0.28, The Nights |
| goodbye | Fail 0.00, clarified | Pass 0.37, Comptine d'un autre été, l'après-midi | Pass 0.37, Comptine d'un autre été, l'après-midi |
| lazy afternoon | Fail 0.00, clarified | Pass 0.49, Don't Know Why | Pass 0.74, Neon Tapestries |
| first warm day | Fail 0.00, clarified | Pass 0.49, It Was A Good Day | Pass 0.71, It Was A Good Day |
| **Total** | **18/23** passed, avg conf 0.43 | **21/23** passed, avg conf 0.47 | **22/23** passed, avg conf 0.52 |
