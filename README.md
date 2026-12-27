# Predicting Option Greeks with Machine Learning

Option Greeks measure how an option's price reacts to changes in the market. This project tests how well machine learning models can learn three of them, and where they break down:

- **Delta:** how much the option price moves when the stock moves by $1
- **Gamma:** how quickly delta itself changes
- **Vega:** how much the option price moves when volatility changes

The Black-Scholes formula gives exact values for all three, so I can measure exactly how far off each model is. The goal isn't to replace the formula. It's to learn where these models can be trusted, which matters for pricing models that are too slow to compute directly.

**[Open the notebook](option_greeks_ml.ipynb)**

## Results

Test R² on 10,000 held-out options, from 50,000 synthetic contracts:

| Model | Delta | Gamma | Vega |
|---|---|---|---|
| Linear regression | 0.890 | 0.060 | 0.595 |
| Random forest | 0.9995 | 0.987 | 0.998 |
| Gradient boosting | 0.9997 | 0.994 | 0.999 |

## The weak spot

Options within 10% of the strike and under 3 months from expiry were only **2.2% of the test set, but caused 63.1% of the squared gamma error**. Gamma changes fastest there, and the model had few training examples to learn from.

![Mean absolute gamma error by moneyness and time to expiry](gamma_error_heatmap.png)

## The fix

I added 10,000 training options from that region and compared the result with adding 10,000 random ones:

| Training data | Overall RMSE | Weak spot RMSE | Elsewhere RMSE |
|---|---|---|---|
| Original | 0.0620 | 0.3349 | 0.0381 |
| +10k random | 0.0524 | 0.2716 | 0.0343 |
| +10k targeted | 0.0436 | 0.1005 | 0.0415 |

Targeted sampling cut error in the weak spot by 70%, versus 19% for random data. The tradeoff was about 9% higher error everywhere else.

## Limitations

The data is synthetic and assumes constant volatility, which real markets don't have. The sampling experiment used one random seed, so the exact percentages would vary between runs.

## Run it

Open the notebook in Google Colab, or install the packages and run it locally:

```
pip install numpy pandas scipy matplotlib scikit-learn==1.6.1 notebook
```

Other scikit-learn versions can give slightly different numbers.
