import argparse
import sys
import os
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoFeatureExtractor
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from utils import compute_eer
from models import Hubert, Wav2Vec2, Wav2Vec2BERT, Whisper, CLAP
from data_utils import get_wavefake_loader, get_in_the_wild_loader, get_libri_loader, get_custom_loader
device = "cuda" if torch.cuda.is_available() else "cpu"

def run_validation(model, feature_extractor, data_loader, sr):

    outputs_list = []
    labels_list = []
    train_loss = []
    num_total = 0

    model.eval()
    with torch.no_grad():
        for batch_x, batch_y, name in tqdm(data_loader, desc="Evaluating"):
            batch_size = batch_x.size(0)
            num_total += batch_size
            batch_x = batch_x.numpy()
            inputs = feature_extractor(batch_x, sampling_rate=sr, return_attention_mask=True,padding_value=0, return_tensors="pt").to(device)
            batch_y = batch_y.to(device)
            inputs['labels'] = batch_y
            outputs = model(**inputs)
            train_loss.append(outputs.loss.item())
            batch_probs = outputs.logits.softmax(dim=-1)
            batch_label = batch_y.detach().to('cpu').numpy().tolist()
            outputs_list.extend(batch_probs[:, 1].tolist())
            labels_list.extend(batch_label)

        auroc = roc_auc_score(labels_list, outputs_list)
        eer = compute_eer(np.array(labels_list), np.array(outputs_list))
        preds = (np.array(outputs_list) > eer[1]).astype(int)
        acc = np.mean(np.array(labels_list) == np.array(preds))
        prec = precision_score(labels_list, preds)
        recall = recall_score(labels_list, preds)
        f1 = f1_score(labels_list, preds)
        print(f'Validation Accuracy: {acc} \t F1: {f1} \t Precision: {prec} \t Recall: {recall}, AUROC: {auroc} \t EER: {eer}')

    return acc, auroc, eer

def main(args):

    if args.model == 'wave2vec2bert':
        model_name = "facebook/w2v-bert-2.0"
        model = Wav2Vec2BERT(model_name)
        sampling_rate = 16000
    elif args.model == 'wave2vec2':
        model_name = "facebook/wav2vec2-large-960h"
        model = Wav2Vec2(model_name)
        sampling_rate = 16000
    elif args.model == 'hubert':
        model_name = "facebook/hubert-large-ls960-ft"
        model = Hubert(model_name)
        sampling_rate = 16000
    elif args.model == 'whisper-small':
        model_name = f"openai/{args.model}"
        model = Whisper(model_name)
        sampling_rate = 16000
    elif args.model == 'whisper-large':
        model_name = f"openai/{args.model}"
        model = Whisper(model_name)
        sampling_rate = 16000
    else:
        raise ValueError(f"Model {args.model} not supported")
    model = model.to(device)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)

    wave_trn_loader, wave_dev_loader, wave_eval_loader = get_wavefake_loader('./data/wavefake', seed=args.seed, batch_size=args.batch_size)
    in_the_wild_loader = get_in_the_wild_loader("./data/in_the_wild/", seed=args.seed, batch_size=args.batch_size)
    libri_trn_loader, libri_dev_loader, libri_eval_loader = get_libri_loader("./data/LibriSeVoc/", seed=args.seed, batch_size=args.batch_size)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.eval_ckpt is not None:
        model.load_state_dict(torch.load(f"ckpt/{args.eval_ckpt}", map_location=device))
        print(f"Loaded model from {args.eval_ckpt}")

    if args.eval:
        if args.dataset == 'Wavefake':
            print("Start evaluating Wavefake")
            run_validation(model, feature_extractor, wave_eval_loader,sr=sampling_rate)
        elif args.dataset == 'LibriSeVoc':
            print("Start evaluating LibriSeVoc")
            run_validation(model, feature_extractor, libri_eval_loader,sr=sampling_rate)
        elif args.dataset == 'In-the-wild':
            print("Start evaluating In-the-wild")
            run_validation(model, feature_extractor, in_the_wild_loader, sr=sampling_rate)
        elif args.dataset == 'SONAR':
            datasets = ['prompttts2', 'naturalspeech3', 'valle', 'voicebox', 'flashspeech', 'audiogen', 'xtts', 'seedtts',
                        'openai']
            for dataset in datasets:
                print(f"Evaluating {dataset}")
                eval_loader = get_custom_loader(1234, batch_size=16, dataset=dataset)  # Custom dataset
                run_validation(model, feature_extractor, eval_loader,sr=sampling_rate)
        elif args.dataset == 'all':
            print("Start evaluating all datasets")
            run_validation(model, feature_extractor, wave_eval_loader,sr=sampling_rate)
            run_validation(model, feature_extractor, libri_eval_loader,sr=sampling_rate)
            run_validation(model, feature_extractor, in_the_wild_loader,sr=sampling_rate)
            datasets = ['prompttts2', 'naturalspeech3', 'valle', 'voicebox', 'flashspeech', 'audiogen', 'xtts', 'seedtts',
                        'openai']
            for dataset in datasets:
                print(f"Evaluating {dataset}")
                eval_loader = get_custom_loader(1234, batch_size=16, dataset=dataset)  # Custom dataset
                run_validation(model, feature_extractor, eval_loader,sr=sampling_rate)
        else:
            raise ValueError(f"Dataset {args.dataset} not supported")

        sys.exit(0)

    outputs_list = []
    labels_list = []
    train_loss = []
    auroc_list = []
    acc_list = []
    err_list = []
    num_total = 0

    model.train()
    for epoch in range(args.epochs):
        steps = 0
        for batch_x, batch_y, name in tqdm(wave_trn_loader, desc="Finetuning"):
            batch_size = batch_x.size(0)
            num_total += batch_size
            steps += 1
            batch_x = batch_x.numpy()
            inputs = feature_extractor(batch_x, sampling_rate=sampling_rate, return_attention_mask=True, padding_value=0, return_tensors="pt").to(device)
            batch_y = batch_y.to(device)
            inputs['labels'] = batch_y
            outputs = model(**inputs)
            train_loss.append(outputs.loss.item())
            batch_probs = outputs.logits.softmax(dim=-1)
            batch_label = batch_y.detach().to('cpu').numpy().tolist()
            outputs_list.extend(batch_probs[:, 1].tolist())
            labels_list.extend(batch_label)
            optim.zero_grad()
            outputs.loss.backward()
            optim.step()

            if steps % args.eval_steps == 0:
                eval_acc, eval_auroc, eval_eer = run_validation(model, feature_extractor, wave_dev_loader,sr=sampling_rate)
                auroc_list.append(eval_auroc)
                acc_list.append(eval_acc)
                err_list.append(eval_eer[0])
                model.train()

        auroc = roc_auc_score(labels_list, outputs_list)
        eer = compute_eer(np.array(labels_list), np.array(outputs_list))
        print(f'Training epoch: {epoch} \t AUROC: {auroc} \t EER: {eer}')

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(model.state_dict(), f'{args.output_dir}/{args.model}_epoch_{args.epochs}_lr_{args.lr}_bs_{args.batch_size}.pth')

    result_dir = os.path.join(args.output_dir, "model_results")
    os.makedirs(result_dir, exist_ok=True)
    with open(os.path.join(result_dir, f"{args.model}_results.txt"), "w", encoding="utf-8") as file:
        file.write(f"Training AUROC: {auroc} \t EER: {eer} \t Accuracy: {acc_list[-1]}\n")

    print('finished')




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SONAR system")
    parser.add_argument("--output_dir",
                        default="./ckpt/",
                        type=str,
                        help="output directory of model checkpoints")
    parser.add_argument("--seed",
                        type=int,
                        default=1234,
                        help="random seed (default: 123)")
    parser.add_argument("--eval",
                        action="store_true",
                        default=False,
                        help="when this flag is given, evaluates given model and exit")

    parser.add_argument("--dataset",type=str,default='Wavefake',help="Dataset to use for training and evaluation. Options: Wavefake, LibriSeVoc, In-the-wild, SONAR")
    parser.add_argument("--resume", type=bool, default=False, help="Resume training and evaluation from a checkpoint")
    parser.add_argument("--model", type=str, default='whisper-small', help="Model to use for training and evaluation. Options: wave2vec2, wave2vec2bert, hubert, whisper-small, whisper-large")
    parser.add_argument("--epochs", type=int, default=3, help="number of epochs to train")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-5, help="weight decay for optimizer")
    parser.add_argument("--eval_steps", type=int, default=500, help="evaluation steps")
    parser.add_argument("--eval_ckpt", type=str, help="path to checkpoints")


    main(parser.parse_args())