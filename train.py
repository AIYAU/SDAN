
import numpy as np
import os
import argparse
import pickle
import time
import imp
import logging
from sklearn import metrics
from sklearn.neighbors import KNeighborsClassifier

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter

from model.mapping import Mapping
from model.encoder import Encoder
from utils.dataloader import get_HBKC_data_loader, Task, get_target_dataset
from utils import utils, loss_function, data_augment

# 动态归一化函数
def dynamic_normalization(train_features, test_features, semantic_features, alpha=0.7):
    """
    动态调整特征归一化，结合支持集和测试数据的分布
    Args:
        train_features: 支持集特征
        test_features: 测试特征
        semantic_features: 语义特征
        alpha: 平衡参数，控制支持集和测试集分布的权重
    Returns:
        normalized_train_features: 归一化后的支持集特征
        normalized_test_features: 归一化后的测试特征
    """
    # 计算支持集特征的统计信息
    train_mean = train_features.mean(dim=0)
    train_std = train_features.std(dim=0)
    
    # 计算测试集特征的统计信息
    test_mean = test_features.mean(dim=0)
    test_std = test_features.std(dim=0)
    
    # 计算语义特征的统计信息（确保维度匹配）
    semantic_mean = semantic_features.mean(dim=0)
    semantic_std = semantic_features.std(dim=0)
    
    # 如果语义特征维度不匹配，使用线性投影到128维
    if semantic_features.shape[1] != 128:
        # 创建线性投影层
        projection = torch.nn.Linear(semantic_features.shape[1], 128).to(semantic_features.device)
        semantic_features = projection(semantic_features)
        semantic_mean = semantic_features.mean(dim=0)
        semantic_std = semantic_features.std(dim=0)
    
    # 动态调整归一化参数
    combined_mean = alpha * train_mean + (1 - alpha) * test_mean
    combined_std = alpha * train_std + (1 - alpha) * test_std
    
    # 添加语义正则化项
    semantic_weight = 0.1
    combined_mean = combined_mean + semantic_weight * semantic_mean
    combined_std = combined_std + semantic_weight * semantic_std
    
    # 归一化
    normalized_train_features = (train_features - combined_mean) / (combined_std + 1e-8)
    normalized_test_features = (test_features - combined_mean) / (combined_std + 1e-8)
    
    return normalized_train_features, normalized_test_features

# 语义正则化函数
def semantic_regularization(test_features, semantic_features, lambda_reg=0.1):
    """
    语义正则化：最小化测试特征与最近语义原型的距离
    Args:
        test_features: 测试特征
        semantic_features: 语义特征
        lambda_reg: 正则化权重
    Returns:
        regularization_loss: 语义正则化损失
    """
    # 如果语义特征维度不匹配，使用线性投影到128维
    if semantic_features.shape[1] != 128:
        projection = torch.nn.Linear(semantic_features.shape[1], 128).to(semantic_features.device)
        semantic_features = projection(semantic_features)
    
    # 计算测试特征与语义特征的距离
    distances = torch.cdist(test_features, semantic_features, p=2)
    
    # 找到最近的语义原型
    min_distances, _ = torch.min(distances, dim=1)
    
    # 计算正则化损失
    regularization_loss = lambda_reg * torch.mean(min_distances)
    
    return regularization_loss

# 特征对齐函数
def feature_alignment(train_features, test_features, semantic_features, alignment_weight=0.5):
    """
    特征对齐：确保测试特征与语义原型的分布对齐
    Args:
        train_features: 支持集特征
        test_features: 测试特征
        semantic_features: 语义特征
        alignment_weight: 对齐权重
    Returns:
        aligned_test_features: 对齐后的测试特征
    """
    # 如果语义特征维度不匹配，使用线性投影到128维
    if semantic_features.shape[1] != 128:
        projection = torch.nn.Linear(semantic_features.shape[1], 128).to(semantic_features.device)
        semantic_features = projection(semantic_features)
    
    # 计算语义原型
    semantic_prototypes = semantic_features.mean(dim=0, keepdim=True)
    
    # 计算测试特征与语义原型的相似度
    similarity = F.cosine_similarity(test_features, semantic_prototypes.expand_as(test_features), dim=1)
    
    # 基于相似度调整特征
    alignment_factor = alignment_weight * similarity.unsqueeze(1)
    aligned_test_features = test_features + alignment_factor * (semantic_prototypes.expand_as(test_features) - test_features)
    
    return aligned_test_features

# 改进的原型分类器
def prototype_classifier(train_features, train_labels, test_features, semantic_features, num_classes):
    """
    基于语义正则化的原型分类器
    Args:
        train_features: 支持集特征
        train_labels: 支持集标签
        test_features: 测试特征
        semantic_features: 语义特征
        num_classes: 类别数量
    Returns:
        predictions: 预测标签
    """
    # 如果语义特征维度不匹配，使用线性投影到128维
    if semantic_features.shape[1] != 128:
        projection = torch.nn.Linear(semantic_features.shape[1], 128).to(semantic_features.device)
        semantic_features = projection(semantic_features)
    
    # 计算每个类别的原型
    prototypes = torch.zeros(num_classes, train_features.shape[1]).to(train_features.device)
    for class_id in range(num_classes):
        class_mask = (train_labels == class_id)
        if class_mask.sum() > 0:
            prototypes[class_id] = train_features[class_mask].mean(dim=0)
        else:
            # 如果没有该类别的样本，使用语义特征
            prototypes[class_id] = semantic_features[class_id]
    
    # 计算测试特征与所有原型的距离
    distances = torch.cdist(test_features, prototypes, p=2)
    
    # 添加语义正则化项
    semantic_distances = torch.cdist(test_features, semantic_features, p=2)
    min_semantic_distances, _ = torch.min(semantic_distances, dim=1)
    
    # 结合欧几里得距离和语义距离
    lambda_semantic = 0.3
    combined_distances = distances + lambda_semantic * min_semantic_distances.unsqueeze(1)
    
    # 预测最近的类别
    predictions = torch.argmin(combined_distances, dim=1)
    
    return predictions

parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument('--config', type=str, default=os.path.join( './config', 'Indian_pines.py'))
args = parser.parse_args()

# load hyperparameters
config = imp.load_source("", args.config).config
train_opt = config['train_config']
data_path = config['data_path']
source_data = config['source_data']
target_data = config['target_data']
target_data_gt = config['target_data_gt']
log_dir = config['log_dir']
patch_size = train_opt['patch_size']
batch_task = train_opt['batch_task']
emb_size = train_opt['d_emb']
SRC_INPUT_DIMENSION = train_opt['src_input_dim']
TAR_INPUT_DIMENSION = train_opt['tar_input_dim']
N_DIMENSION = train_opt['n_dim']
SHOT_NUM_PER_CLASS = train_opt['shot_num_per_class']
QUERY_NUM_PER_CLASS = train_opt['query_num_per_class']
EPISODE = train_opt['episode']
LEARNING_RATE = train_opt['lr']
GPU = config['gpu']
TAR_CLASS_NUM = train_opt['tar_class_num'] # the number of class
TAR_LSAMPLE_NUM_PER_CLASS = train_opt['tar_lsample_num_per_class'] # the number of labeled samples per class
WEIGHT_DECAY = train_opt['weight_decay']

utils.same_seeds(0)

# get src/tar class number -> label semantic vector
labels_src = ["water", "bare soil school", "bare soil park", "bare soil farmland", "natural plants", "weeds in farmland", "forest", "grass", "rice field grown", "rice field first stage", "row crops", "plastic house", "manmade non dark", "manmade dark", "manmade blue", "manmade red", "manmade grass", "asphalt"]

# IP
labels_tar = ["Alfalfa", "Corn notill", "Corn mintill", "Corn", "Grass pasture", "Grass trees", "Grass pasture mowed", "Hay windrowed", "Oats", "Soybean notill", "Soybean mintill", "Soybean clean", "Wheat", "Woods", "Buildings Grass Trees Drives", "Stone Steel Towers"]

# houston
# labels_tar = ["Healthy grass", "Stressed grass", "Synthetic grass", "Trees", "Soil", "Water", "Residential", "Commercial", "Road", "Highway", "Railway", "Parking Lot 1", "Parking Lot 2", "Tennis Court", "Running Track"]

# salinas
# labels_tar = ["Brocoli green weeds 1", "Brocoli green weeds 2", "Fallow", "Fallow rough plow", "Fallow smooth", "Stubble", "Celery", "Grapes untrained", "Soil vinyard develop", "Corn senesced green weeds","Lettuce romaine 4wk", "Lettuce romaine 5wk", "Lettuce romaine 6wk", "Lettuce romaine 7wk" , "Vinyard untrained", "Vinyard vertical trellis"]

# longkou
# labels_tar = ["Corn", "Cotton", "Sesame", "Broad-leaf soybean", "Narrow-leaf soybean", "Rice", "Water", "Roads and houses", "Mixed weed"]

####进行标签增强



# from transformers import BertModel, BertTokenizer
# model = BertModel.from_pretrained('pretrain-model/bert-base-uncased')
# model.eval()
# tokenizer = BertTokenizer.from_pretrained('pretrain-model/bert-base-uncased')
from utils.bge import SiliconFlowModel, SiliconFlowTokenizer
model = SiliconFlowModel("sk-jqfchwqyyallcizqhumepgoaypixpkobrvqohxfmwxleztla", model="BAAI/bge-large-zh-v1.5")
model.eval()
tokenizer = SiliconFlowTokenizer()


encoded_inputs_src = tokenizer(labels_src, padding=True, truncation=True, return_tensors='pt')
with torch.no_grad():
    outputs_src = model(**encoded_inputs_src)
semantic_mapping_src = outputs_src.last_hidden_state[:, 0, :]  # (num_classess, 768)

encoded_inputs_tar = tokenizer(labels_tar, padding=True, truncation=True, return_tensors='pt')
with torch.no_grad():
    outputs_tar = model(**encoded_inputs_tar)
semantic_mapping_tar = outputs_tar.last_hidden_state[:, 0, :]  # (num_classess, 768)

semantic_mapping_src = semantic_mapping_src.cpu().numpy()
semantic_mapping_tar = semantic_mapping_tar.cpu().numpy()

# load source domain data
with open(os.path.join(data_path, source_data), 'rb') as handle:
    source_imdb = pickle.load(handle)

data_train = source_imdb['data']
labels_train = source_imdb['Labels']

keys_all_train = sorted(list(set(labels_train)))
label_encoder_train = {}
for i in range(len(keys_all_train)):
    label_encoder_train[keys_all_train[i]] = i
train_dict = {}
for class_, path in zip(labels_train, data_train):
    if label_encoder_train[class_] not in train_dict:
        train_dict[label_encoder_train[class_]] = []
    train_dict[label_encoder_train[class_]].append(path)
del keys_all_train
del label_encoder_train

metatrain_data = utils.sanity_check(train_dict)

for class_ in metatrain_data:
    for i in range(len(metatrain_data[class_])):
        metatrain_data[class_][i] = np.transpose(metatrain_data[class_][i], (2, 0, 1))

# load target data
test_data = os.path.join(data_path,target_data)
test_label = os.path.join(data_path,target_data_gt)
Data_Band_Scaler, GroundTruth = utils.load_data(test_data, test_label)

# loss init
crossEntropy = nn.CrossEntropyLoss().to(GPU)
cos_criterion = nn.CosineSimilarity(dim=1).to(GPU)
infoNCE_Loss = loss_function.ContrastiveLoss(batch_size=TAR_CLASS_NUM).to(GPU)

SupConLoss_t = loss_function.SupConLoss(temperature=0.1).to(GPU)

# experimental result index
nDataSet = 10
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, TAR_CLASS_NUM])
k = np.zeros([nDataSet, 1])
best_predict_all = []
best_G, best_RandPerm, best_Row, best_Column, best_nTrain = None,None,None,None,None

seeds = [1236, 1237, 1226, 1227, 1211, 1212, 1216, 1240, 1222, 1223]

# log setting
experimentSetting = '{}way_{}shot_{}'.format(TAR_CLASS_NUM, TAR_LSAMPLE_NUM_PER_CLASS, target_data.split('/')[0])
utils.set_logging_config(os.path.join(log_dir, experimentSetting), nDataSet)
logger = logging.getLogger('main')
logger.info('seeds_list:{}'.format(seeds))

for iDataSet in range(nDataSet):
    logger.info('emb_size:{}'.format(emb_size))
    logger.info('patch_size:{}'.format(patch_size))
    logger.info('seeds:{}'.format(seeds[iDataSet]))

    utils.same_seeds(seeds[iDataSet])

    # load target domain data for training and testing
    train_loader, test_loader, target_da_metatrain_data, G, RandPerm, Row, Column,nTrain, _, _ = get_target_dataset(
        Data_Band_Scaler=Data_Band_Scaler,
        GroundTruth=GroundTruth,
        class_num=TAR_CLASS_NUM,
        tar_lsample_num_per_class=TAR_LSAMPLE_NUM_PER_CLASS,
        shot_num_per_class=TAR_LSAMPLE_NUM_PER_CLASS,
        patch_size=patch_size)



    num_supports, num_samples, query_edge_mask, evaluation_mask = utils.preprocess(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS, batch_task, GPU)

    mapping_src = Mapping(SRC_INPUT_DIMENSION, N_DIMENSION).to(GPU)
    mapping_tar = Mapping(TAR_INPUT_DIMENSION, N_DIMENSION).to(GPU)
    encoder = Encoder(n_dimension=N_DIMENSION, patch_size=patch_size, emb_size=emb_size, dropout=0.3).to(GPU)

    mapping_src_optim = torch.optim.SGD(mapping_src.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)
    mapping_tar_optim = torch.optim.SGD(mapping_tar.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)
    encoder_optim = torch.optim.SGD(encoder.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=WEIGHT_DECAY)

    mapping_src.apply(utils.weights_init)
    mapping_tar.apply(utils.weights_init)
    encoder.apply(utils.weights_init)

    mapping_src.to(GPU)
    mapping_tar.to(GPU)
    encoder.to(GPU)

    mapping_src.train()
    mapping_tar.train()
    encoder.train()

    logger.info("Training...")
    last_accuracy = 0.0
    best_episode = 0
    total_hit_src, total_num_src, total_hit_tar, total_num_tar, acc_src, acc_tar = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    train_start = time.time()
    writer = SummaryWriter()


    for episode in range(EPISODE):
        # source and target few-shot learning
        task_src = Task(metatrain_data, TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)
        support_dataloader_src = get_HBKC_data_loader(task_src, num_per_class=SHOT_NUM_PER_CLASS, split="train", shuffle=False)
        query_dataloader_src = get_HBKC_data_loader(task_src, num_per_class=QUERY_NUM_PER_CLASS, split="test", shuffle=False)

        task_tar = Task(target_da_metatrain_data, TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)
        support_dataloader_tar = get_HBKC_data_loader(task_tar, num_per_class=SHOT_NUM_PER_CLASS, split="train", shuffle=False)
        query_dataloader_tar = get_HBKC_data_loader(task_tar, num_per_class=QUERY_NUM_PER_CLASS, split="test", shuffle=False)

        support_src, support_label_src = next(iter(support_dataloader_src))
        query_src, query_label_src = next(iter(query_dataloader_src))
        support_real_labels_src = task_src.support_real_labels
        support_real_labels_tar = task_tar.support_real_labels


        semantic_support_src = torch.zeros(TAR_CLASS_NUM, 1024)
        for i, class_id in enumerate(support_real_labels_src) :
            semantic_support_src[i] = torch.from_numpy(semantic_mapping_src[class_id])

        semantic_support_tar = torch.zeros(TAR_CLASS_NUM, 1024)
        for i, class_id in enumerate(support_real_labels_tar):
            semantic_support_tar[i] = torch.from_numpy(semantic_mapping_tar[class_id])

        support_tar, support_label_tar = next(iter(support_dataloader_tar))
        query_tar, query_label_tar = next(iter(query_dataloader_tar))

        support_features_src, semantic_feature_src = encoder(mapping_src(support_src.to(GPU)), semantic_feature=semantic_support_src.to(GPU), s_or_q = "support") # (9, 160)
        query_features_src = encoder(mapping_src(query_src.to(GPU)))

        support_features_tar, semantic_feature_tar = encoder(mapping_tar(support_tar.to(GPU)), semantic_feature=semantic_support_tar.to(GPU), s_or_q = "support")  # (9, 160)
        query_features_tar = encoder(mapping_tar(query_tar.to(GPU)))

        if SHOT_NUM_PER_CLASS > 1:
            support_proto_src = support_features_src.reshape(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)
            support_proto_tar = support_features_tar.reshape(TAR_CLASS_NUM, SHOT_NUM_PER_CLASS, -1).mean(dim=1)

        else:
            support_proto_src = support_features_src
            support_proto_tar = support_features_tar

        logits_src = utils.euclidean_metric(query_features_src, support_proto_src)
        f_loss_src = crossEntropy(logits_src, query_label_src.long().to(GPU))

        logits_tar = utils.euclidean_metric(query_features_tar, support_proto_tar)
        f_loss_tar = crossEntropy(logits_tar, query_label_tar.long().to(GPU))

        f_loss = f_loss_src + f_loss_tar

        # cross-modal alignment loss
        text_align_loss = infoNCE_Loss(semantic_feature_src, support_features_src) + infoNCE_Loss(semantic_feature_tar, support_features_tar)

        loss = f_loss + 2.0 * text_align_loss

        mapping_src.zero_grad()
        mapping_tar.zero_grad()
        encoder.zero_grad()

        loss.backward()

        mapping_src_optim.step()
        mapping_tar_optim.step()
        encoder_optim.step()

        total_hit_src += torch.sum(torch.argmax(logits_src, dim=1).cpu() == query_label_src).item()
        total_num_src += query_src.shape[0]
        acc_src = total_hit_src / total_num_src

        total_hit_tar += torch.sum(torch.argmax(logits_tar, dim=1).cpu() == query_label_tar).item()
        total_num_tar += query_tar.shape[0]
        acc_tar = total_hit_tar / total_num_tar

        if (episode + 1) % 100 == 0:
            logger.info('episode: {:>3d}, f_loss: {:6.4f}, text_align_loss: {:6.4f}, loss: {:6.4f}, acc_src: {:6.4f}, acc_tar: {:6.4f}'.format(
                episode + 1,
                f_loss.item(),
                text_align_loss.item(),
                loss.item(),
                acc_src,
                acc_tar))

            writer.add_scalar('Loss/f_loss', f_loss.item(), episode + 1)
            writer.add_scalar('Loss/text_align_loss', text_align_loss.item(), episode + 1)
            writer.add_scalar('Loss/loss', loss.item(), episode + 1)

            writer.add_scalar('Acc/acc_src', acc_src, episode + 1)
            writer.add_scalar('Acc/acc_tar', acc_tar, episode + 1)

        if (episode + 1) % 500 == 0 or episode == 0:
            with torch.no_grad():
                # test
                logger.info("Testing ...")
                train_end = time.time()
                mapping_tar.eval()
                encoder.eval()
                total_rewards = 0
                counter = 0
                accuracies = []
                predict = np.array([], dtype=np.int64)
                predict_gnn = np.array([], dtype=np.int64)
                labels = np.array([], dtype=np.int64)

                train_datas, train_labels = next(iter(train_loader))

                support_real_labels = train_labels

                semantic_support = torch.zeros(TAR_CLASS_NUM*TAR_LSAMPLE_NUM_PER_CLASS, 1024)
                for i, class_id in enumerate(support_real_labels):
                    semantic_support[i] = torch.from_numpy(semantic_mapping_tar[class_id])

                train_features, _ = encoder(mapping_tar(Variable(train_datas).to(GPU)), semantic_feature = semantic_support.to(GPU),  s_or_q = "support")

                # 收集所有测试特征用于动态归一化
                all_test_features = []
                all_test_labels = []
                for test_datas, test_labels in test_loader:
                    test_features = encoder(mapping_tar((Variable(test_datas).to(GPU))))
                    all_test_features.append(test_features)
                    all_test_labels.append(test_labels)
                
                # 合并所有测试特征
                all_test_features = torch.cat(all_test_features, dim=0)
                all_test_labels = torch.cat(all_test_labels, dim=0)
                
                # 使用动态归一化
                normalized_train_features, normalized_test_features = dynamic_normalization(
                    train_features, all_test_features, semantic_support.to(GPU)
                )
                
                # 应用特征对齐
                aligned_test_features = feature_alignment(
                    normalized_train_features, normalized_test_features, semantic_support.to(GPU)
                )
                
                # 计算语义正则化损失（用于监控）
                semantic_reg_loss = semantic_regularization(aligned_test_features, semantic_support.to(GPU))
                logger.info(f'Semantic regularization loss: {semantic_reg_loss.item():.4f}')

                # 使用改进的原型分类器
                logger.info("Using improved prototype classifier with semantic regularization...")
                
                # 重新遍历测试数据
                test_idx = 0
                for test_datas, test_labels in test_loader:
                    batch_size = test_labels.shape[0]
                    
                    # 获取对应的归一化特征
                    batch_test_features = aligned_test_features[test_idx:test_idx + batch_size]
                    test_idx += batch_size
                    
                    # 使用原型分类器进行预测
                    predict_labels = prototype_classifier(
                        normalized_train_features, 
                        train_labels.clone().detach().to(GPU), 
                        batch_test_features, 
                        semantic_support.to(GPU), 
                        TAR_CLASS_NUM
                    )
                    predict_labels = predict_labels.cpu().numpy()
                    test_labels = test_labels.numpy()
                    rewards = [1 if predict_labels[j] == test_labels[j] else 0 for j in range(batch_size)]

                    total_rewards += np.sum(rewards)
                    counter += batch_size

                    predict = np.append(predict, predict_labels)
                    labels = np.append(labels, test_labels)

                    accuracy = total_rewards / 1.0 / counter
                    accuracies.append(accuracy)

                test_accuracy = 100. * total_rewards / len(test_loader.dataset)
                writer.add_scalar('Acc/acc_test', test_accuracy, episode + 1)

                logger.info('\t\tAccuracy: {}/{} ({:.2f}%)\n'.format(total_rewards, len(test_loader.dataset), 100. * total_rewards / len(test_loader.dataset)))
                test_end = time.time()

                mapping_tar.train()
                encoder.train()
                if test_accuracy > last_accuracy:
                    last_accuracy = test_accuracy
                    best_episode = episode
                    acc[iDataSet] = 100. * total_rewards / len(test_loader.dataset)
                    OA = acc
                    C = metrics.confusion_matrix(labels, predict)
                    A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=float)
                    best_predict_all = predict
                    best_G, best_RandPerm, best_Row, best_Column, best_nTrain = G, RandPerm, Row, Column, nTrain
                    k[iDataSet] = metrics.cohen_kappa_score(labels, predict)

                logger.info('best episode:[{}], best accuracy={}'.format(best_episode + 1, last_accuracy))

    logger.info('iter:{} best episode:[{}], best accuracy={}'.format(iDataSet, best_episode + 1, last_accuracy))
    logger.info ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
    logger.info("accuracy list: {}".format(acc))
    logger.info('***********************************************************************************')


OAMean = np.mean(acc)
OAStd = np.std(acc)

AA = np.mean(A, 1)
AAMean = np.mean(AA,0)
AAStd = np.std(AA)

kMean = np.mean(k)
kStd = np.std(k)

AMean = np.mean(A, 0)
AStd = np.std(A, 0)

logger.info ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
logger.info ("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
logger.info ("average OA: " + "{:.2f}".format(OAMean) + " +- " + "{:.2f}".format( OAStd))
logger.info ("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
logger.info ("average kappa: " + "{:.4f}".format(100 *kMean) + " +- " + "{:.4f}".format(100 *kStd))
logger.info ("accuracy list: {}".format(acc))
logger.info ("accuracy for each class: ")
for i in range(TAR_CLASS_NUM):
    logger.info ("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))


#################classification map################################
for i in range(len(best_predict_all)):
    best_G[best_Row[best_RandPerm[best_nTrain + i]]][best_Column[best_RandPerm[best_nTrain + i]]] = best_predict_all[i] + 1

hsi_pic = np.zeros((best_G.shape[0], best_G.shape[1], 3))
for i in range(best_G.shape[0]):
    for j in range(best_G.shape[1]):
        if best_G[i][j] == 0:
            hsi_pic[i, j, :] = [0, 0, 0]
        if best_G[i][j] == 1:
            hsi_pic[i, j, :] = [0, 0, 1]
        if best_G[i][j] == 2:
            hsi_pic[i, j, :] = [0, 1, 0]
        if best_G[i][j] == 3:
            hsi_pic[i, j, :] = [0, 1, 1]
        if best_G[i][j] == 4:
            hsi_pic[i, j, :] = [1, 0, 0]
        if best_G[i][j] == 5:
            hsi_pic[i, j, :] = [1, 0, 1]
        if best_G[i][j] == 6:
            hsi_pic[i, j, :] = [1, 1, 0]
        if best_G[i][j] == 7:
            hsi_pic[i, j, :] = [0.5, 0.5, 1]
        if best_G[i][j] == 8:
            hsi_pic[i, j, :] = [0.65, 0.35, 1]
        if best_G[i][j] == 9:
            hsi_pic[i, j, :] = [0.75, 0.5, 0.75]
        if best_G[i][j] == 10:
            hsi_pic[i, j, :] = [0.75, 1, 0.5]
        if best_G[i][j] == 11:
            hsi_pic[i, j, :] = [0.5, 1, 0.65]
        if best_G[i][j] == 12:
            hsi_pic[i, j, :] = [0.65, 0.65, 0]
        if best_G[i][j] == 13:
            hsi_pic[i, j, :] = [0.75, 1, 0.65]
        if best_G[i][j] == 14:
            hsi_pic[i, j, :] = [0, 0, 0.5]
        if best_G[i][j] == 15:
            hsi_pic[i, j, :] = [0, 1, 0.75]
        if best_G[i][j] == 16:
            hsi_pic[i, j, :] = [0.5, 0.75, 1]

halfwidth = patch_size // 2
utils.classification_map(hsi_pic[halfwidth:-halfwidth, halfwidth:-halfwidth, :], best_G[halfwidth:-halfwidth, halfwidth:-halfwidth], 24,  "classificationMap/IP_{}shot.png".format(TAR_LSAMPLE_NUM_PER_CLASS))
