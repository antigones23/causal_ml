# Causal ML Project

In this project, I was interested in which causal ML methods were best at identifying the true causal effect of a treatment when confounding was present. Importantly, the true treatment effect was known all along.  

I generated 5,000 participants with five features, $(X_1,X_2,X_3,X_4,X_5)$. Each feature was independently sampled from a standard normal distribution. The baseline change for each participant without treatment was $\mu(X)=2+1.5X_1-2X_2+0.5X_3^2+\sin(X_4)$ and the true treatment effect was $\tau(X)=2+X_1-0.5X_2+0.75X_3^2$.

The final observed outcome was $Y=\mu(X)+T\tau(X)+\epsilon$.


## Stage 1: Random Assigned Treatment (NO CONFOUNDING)

At first, I randomly assigned treatment to half the population and measured the Average Treatment Effect (ATE). Because treatments were randomly assigned, the estimated ATE was nearly the true ATE.

To estimate ATE for each individual, I trained a T-Learner model. It used random forest regressor to identify the predicted outcome for the treated group and the untreated group separately. Once it identified these relationships, I looked at the outcome when I applied treatment to all participants and the outcome when all participants did not receive treatment. I subtracted these to get the predicted effect of treatment for each individual with $\hat{\tau}(X_i)=\hat{Y}_i(1)-\hat{Y}_i(0)$. 

Because the group that received treatment and the group that did not receive treatment were very comparable (they were completely randomly assigned without confounding), this achieved a low Precision in Estimation of Heterogeneous Effect (PEHE) score of 0.77. 

## Stage 2: Introduce Confounding

Next, I assigned each participant a treatment score of $1.5X_1-X_2+0.5X_4$. I converted this to a treatment propensity using the sigmoid function. Based on the formula, it is easy to see participants with higher X1 values are more likely to be treated. However, per the baseline effect formula of  $\mu(X)=2+1.5X_1-2X_2+0.5X_3^2+\sin(X_4)$ they also experience a higher baseline change without the treatment. This means we cannot entirely attribute the outcome to the treatment. 

In fact, if we naively subtract the mean of the outcomes of treated people and the mean of the outcomes of untreated people, we get an ATE value of 6.3. The true value is 2.75. PEHE jumps up to 1 in our T-learner model. 

## Stage 3: Inverse Probability Weighting 

Or PEHE in T-learner is so high because the model has few data points where X1 is high and the participant is untreated and few data points where X1 is low and the participant is treated. So when we eventually apply treatment to all participants and measure the outcome and apply no treatment to all participants and measure the outcome, the model struggles. 

So we combat this with inverse probability weighting (IPW). If a participant unexpectedly receives treatment or unexpectedly does not receive treatment, this data point is weighted more. Now, IPW ATE and True ATE are much more similar. One drawback with IPW is we had to have the explicit treatment score. We also had to have enough overlap such that we had participants unexpectedly getting treatment and vice versa. 

## Stage 4: Double Machine Learning

Double machine learning addresses confounding by removing the parts of outcome and propensity that are explained by the features themselves. First, I trained a machine learning model to predict outcome using (X): $\hat{Y}(X)\approx E[Y\mid X]$. I then calculated the outcome residual:$\tilde{Y}=Y-\hat{Y}(X)$. I did the same with the probability a participant is treated, yielding a residual of $\tilde{T}=T-\hat{T}(X)$. At this point, we look at the relationship between these two residuals to focus on variation in treatment that cannot be predicted from an individuals characteristics. 

## Stage 5: Cross Fitting










