# World Cup Challenge EV Maximiser

## Challenge Rules:

- Pick the winner of each world cup group stage game.
- 10 points if you get it correct, HOWEVER, it is divided by the number of other people who also picked that outcome.
    - i.e. in a game like Mexico vs South Africa, if 100 people pick Mexico, and then Mexico win, each player that picked Mexico would recieve $\frac{10}{100} = 0.1$.

## Strategy

The strategy uses betting-market odds to estimate the true probability of each match outcome (home win, draw, away win), then removes the bookmaker's vig so the probabilities sum to 100%.

It then models how other players are likely to pick outcomes, assuming many participants disproportionately choose favourites. For each possible pick, it calculates the expected score by balancing **probability of being correct** against **how many other people are likely to make the same pick**.

The optimiser selects the outcome with the highest expected value, which is not always the most likely result. In contests where points are shared among everyone who picked correctly, a slightly less likely outcome can be optimal if it is sufficiently under picked by the crowd.