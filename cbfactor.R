## mantel test
# ???????????????
library(dplyr)
library(linkET)
library(ggplot2)

# ????????????
data <- read.csv("MDD&BPD_1159.csv", header = TRUE)

# ????????????
BSL_data <- data[, 2:24]  # BSL23
CESD_data <- data[, 25:ncol(data)]  # CESD20

# Mantel ??????
mantel_results <- mantel_test(
  CESD_data, BSL_data,
  spec_select = list(
    Depressed_Affect = 1:8,
    Positive_Affect = 9:12,
    Somatic_Symptoms = 13:18,
    Interpersonal_Symptoms = 19:20
  ),
  perm = 99) %>%
  mutate(
    rd = cut(r, breaks = c(-Inf, 0.2, 0.4, Inf), labels = c("< 0.2", "0.2 - 0.4", ">= 0.4")),
    pd = cut(p, breaks = c(-Inf, 0.01, 0.05, Inf), labels = c("< 0.01", "0.01 - 0.05", ">= 0.05"))
  )

# ?????? Pearson ?????????????????????
corr_plot <- qcorrplot(correlate(BSL_data), type = "upper", diag = FALSE) +
  geom_square() +
  geom_couple(
    aes(colour = pd, size = rd),
    data = mantel_results,
    curvature = 0.1,
    node.colour = c("black", "black"),
    node.fill = c("grey", "grey"),
    node.size = c(3.5, 2.5)
  ) +
  scale_fill_gradientn(colours = RColorBrewer::brewer.pal(11, "RdBu"), limits = c(-1, 1), breaks = seq(-1, 1, 0.5)) +
  scale_size_manual(values = c(0.5, 1, 1.5, 2)) +
  scale_colour_manual(values = color_pal(3)) +
  guides(
    size = guide_legend(title = "Mantel's r", override.aes = list(colour = "grey35"), order = 2),
    colour = guide_legend(title = "Mantel's P", override.aes = list(size = 1.5), order = 1),
    fill = guide_colorbar(title = "Pearson's r", order = 3)
  )

# ????????????
ggsave("Mantel_Test_1159_Plot.png", corr_plot, width = 8, height = 6)





# # # # # # # # 
library(qgraph)
library(bootnet)
library(networktools)
library(psych)
library(permutations)
library(ggplot2)
library(reshape2)

# Set working directory

# Load data
data <- read.csv("ZScore_MDD&BPD_1159_5metrics_visualization.csv", header = TRUE)

# Prepare network data
network_data <- data[, -1]

# Estimate network
Network <- estimateNetwork(
  network_data,
  default = "EBICglasso",
  corMethod = "spearman",
  tuning = 0.2
)

n_nodes <- Network$nNode
print(paste("Number of nodes in the network:", n_nodes))

# Communities definition
if (n_nodes == 43) {
  communities <- c(rep(1, 23), rep(2, 20))
} else {
  stop("The number of nodes does not match the expected 43.")
}

# Define custom colors
custom_colors <- c("#F8766D", "#00BFC4")  # red & blue

# Compute nodal and bridge centrality
nodal_centrality <- centrality(Network$graph)
bridge_centrality <- bridge(Network$graph, communities = communities)

# Create bridge metrics dataframe
bridge_metrics <- data.frame(
  BridgeStrength = bridge_centrality$`Bridge Strength`,
  BridgeBetweenness = bridge_centrality$`Bridge Betweenness`,
  BridgeCloseness = bridge_centrality$`Bridge Closeness`,
  BridgeEI1 = bridge_centrality$`Bridge Expected Influence (1-step)`,
  BridgeEI2 = bridge_centrality$`Bridge Expected Influence (2-step)`
)

# 保存数值
write.csv(bridge_metrics, file = "Bridging_Centrality_Metrics.csv", row.names = FALSE)

## ---------------------------
## 方法1: networktools 条形图
## ---------------------------
pdf("Bridging_Centrality_Barplots.pdf", width = 10, height = 8)
plot(bridge_centrality)  # 一次性展示所有指标
dev.off()


## ---------------------------
## 方法2: qgraph 网络可视化
## ---------------------------
metrics_map <- list(
  Strength = "BridgeStrength",
  Betweenness = "BridgeBetweenness",
  Closeness = "BridgeCloseness",
  ExpInf_1step = "BridgeEI1",
  ExpInf_2step = "BridgeEI2"
)

for (metric in names(metrics_map)) {
  metric_col <- metrics_map[[metric]]
  values <- bridge_metrics[[metric_col]]
  
  # 节点大小映射
  if (max(values) == min(values)) {
    vsize <- rep(8, length(values))
  } else {
    vsize <- 8 + 2 * (values - min(values)) / (max(values) - min(values))
  }
  
  pdf(paste0("Bridging_", metric, "_Network.pdf"), width = 12, height = 9)
  qgraph(
    Network$graph,
    layout = qgraph::averageLayout(Network$graph),
    title = paste("Bridging", metric, "Across Communities"),
    title.cex = 1.5,
    labels = colnames(Network$graph),
    label.cex = 1,
    color = custom_colors[communities],
    vsize = vsize,
    edges = TRUE,
    edge.color = "gray",
    negDashed = TRUE,
    mar = c(4, 1, 2, 2),
    legend = TRUE,
    legend.cex = 0.8,
    legend.mode = "style1"
  )
  dev.off()
}

