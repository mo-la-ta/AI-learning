- # 交叉熵损失 = 最大化似然（详细推导）

  ## 一、核心结论
  **最小化交叉熵损失 ⇔ 最大化模型对真实标签的预测概率（似然）**

  ## 二、符号约定
  - 样本：$x_n$（第 $n$ 个样本）
  - 真实标签（独热）：$\hat{y}_n = [\hat{y}_{n1},\dots,\hat{y}_{nC}]$，仅正确类 $c^*$ 为 1
  - 模型输出（Softmax 概率）：$y'_n = [y'_{n1},\dots,y'_{nC}]$
  - 类别数：$C$，样本数：$N$

  ## 三、似然函数定义
  ### 1. 单个样本似然
  $$
  \mathcal{L}_n = p(\hat{y}_n \mid x_n; \theta) = \prod_{c=1}^C (y'_{nc})^{\hat{y}_{nc}} = y'_{nc^*}
  $$

  ### 2. 总似然（独立同分布）
  $$
  \mathcal{L}_{\text{total}} = \prod_{n=1}^N \mathcal{L}_n = \prod_{n=1}^N \prod_{c=1}^C (y'_{nc})^{\hat{y}_{nc}}
  $$

  ## 四、取对数似然
  $$
  \ln\mathcal{L}_{\text{total}} = \sum_{n=1}^N \sum_{c=1}^C \hat{y}_{nc} \cdot \ln(y'_{nc})
  $$

  ## 五、最大化对数似然 ⇔ 最小化负对数似然
  $$
  -\ln\mathcal{L}_{\text{total}} = -\sum_{n=1}^N \sum_{c=1}^C \hat{y}_{nc} \cdot \ln(y'_{nc})
  $$
  这就是**交叉熵损失**。

  ## 六、独热向量下的简化
  $$
  -\ln\mathcal{L}_{\text{total}} = -\sum_{n=1}^N \ln(y'_{nc^*})
  $$
  平均交叉熵：
  $$
  L_{\text{CE}} = \frac{1}{N} \sum_{n=1}^N \left( -\sum_{c=1}^C \hat{y}_{nc} \ln(y'_{nc}) \right)
  $$

  ## 七、最终等价关系
  $$
  \boxed{
  \min L_{\text{CE}} \iff \max \ln\mathcal{L}_{\text{total}} \iff \max \mathcal{L}_{\text{total}}
  }
  $$

  ## 八、MSE 为什么不适合分类？
  ### 1. MSE 定义
  $$
  L_{\text{MSE}} = \frac{1}{N} \sum_{n=1}^N \sum_{c=1}^C (\hat{y}_{nc} - y'_{nc})^2
  $$

  ### 2. 核心问题
  - MSE 优化**概率平方差**，不直接对应似然最大化
  - Softmax 下 MSE 梯度易消失，收敛慢
  - 交叉熵梯度更稳定，训练更快