import argparse
import logging
import os
import random
import re

import numpy as np
import torch

from data_provider.data_factory import data_provider
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_imputation import Exp_Imputation
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from revised_exp.exp_fit_full import Exp_FitFull
from revised_exp.exp_fit_residual import Exp_FitResidual
from revised_exp.legacy_ablation import apply_legacy_ablation
from revised_exp.modes import ALL_ABLATION_MODES, FUSION_MODES, resolve_legacy_weight, validate_mode_args
from revised_exp.results_logger import build_record, git_state, legacy_metrics, log_run
from revised_exp.setting import build_setting
from utils.print_args import print_args

os.environ["TOKENIZERS_PARALLELISM"] = "true"
logger = logging.getLogger('run')


def build_parser():
    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTm1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=48,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=5, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    #  new pars
    parser.add_argument('--llm_model', type=str, default='BERT', help='LLM model') # LLAMA2, LLAMA3, GPT2, BERT, GPT2M, GPT2L, GPT2XL, Doc2Vec, ClosedLLM
    parser.add_argument('--llm_dim', type=int, default='768', help='LLM model dimension')# LLama7b:4096; GPT2-small:768; BERT-base:768
    parser.add_argument('--llm_layers', type=int, default=6)
    parser.add_argument('--text_path', type=str, default="None")
    parser.add_argument('--type_tag', type=str, default="#F#")
    parser.add_argument('--text_len', type=int, default=3)
    parser.add_argument('--learning_rate2', type=float, default=1e-2, help='mlp learning rate')
    parser.add_argument('--learning_rate3', type=float, default=1e-3, help='proj learning rate')
    parser.add_argument('--prompt_weight', type=float, default=0.01, help='prompt weight')#please tune this hyperparameter for combining
    parser.add_argument('--pool_type', type=str, default='avg', help='pooling type') #avg min max attention
    parser.add_argument('--date_name', type=str, default='end_date', help='matching date name in csv') #mlp linear
    parser.add_argument('--addHisRate', type=float, default=0.5, help='add historical rate')
    parser.add_argument('--init_method', type=str, default='normal', help='init method of combined weight')
    parser.add_argument('--learning_rate_weight', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--seed', type=int, default=2024, help='random seed')
    parser.add_argument('--save_name', type=str, default='result_longterm_forecast', help='save name')
    parser.add_argument('--use_fullmodel', type=int, default=0, help='use full model or just encoder')
    parser.add_argument('--use_closedllm', type=int, default=0, help='use closedllm or not')
    parser.add_argument('--huggingface_token', type=str, help='your token of huggingface;need for llama3')

    # audit: explicit fusion / ablation control (see CLAUDE.md "Research plan")
    parser.add_argument('--fusion_mode', type=str, default='legacy', choices=FUSION_MODES,
                        help='legacy: (1-w) f + w (norm_H(G) + B); fit_residual / fit_full: f + G(text, A)')
    parser.add_argument('--ablation_mode', type=str, default='full', choices=ALL_ABLATION_MODES,
                        help='legacy: full|unimodal|prior_only|text_only|text_null|full_null; revised: full|zero_text')
    parser.add_argument('--exp_tag', type=str, default='adhoc', help='experiment group in the results log')
    parser.add_argument('--g_learning_rate', type=float, default=1e-3, help='learning rate of revised G')
    parser.add_argument('--g_hidden', type=int, default=128, help='hidden width of revised G')
    parser.add_argument('--results_log', type=str, default='notes/results/runs.jsonl',
                        help='JSONL file that receives one record per finished run')
    return parser


def finalize_args(args):
    """Upstream argument overrides followed by the audit's mode validation."""
    if args.model == "LightTS":
        if args.pred_len < args.seq_len:
            args.seq_len = args.pred_len
    if args.llm_model == "BERT":
        args.llm_dim = 768
    elif args.llm_model == "GPT2":
        args.llm_dim = 768
    elif args.llm_model == "LLAMA2":
        args.llm_dim = 4096
    elif args.llm_model == "LLAMA3":
        args.llm_dim = 4096
    elif args.llm_model == "GPT2M":
        args.llm_dim = 1024
    elif args.llm_model == "GPT2L":
        args.llm_dim = 1280
    elif args.llm_model == "GPT2XL":
        args.llm_dim = 1600
    elif args.llm_model == "Doc2Vec":
        args.llm_dim = 64
    elif args.llm_model == "ClosedLLM":
        args.llm_model = "BERT"  # just for encoding
        args.llm_dim = 768
        args.use_closedllm = 1

    args.features = 'S'
    args.enc_in = 1
    args.dec_in = 1
    args.c_out = 1
    args.text_emb = args.pred_len
    print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!overwrite features to 'S' for univariate time series data and dim=1")

    validate_mode_args(args)
    args.prompt_weight = resolve_legacy_weight(args)
    return args


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def select_exp(args):
    if args.task_name == 'long_term_forecast':
        return {'legacy': Exp_Long_Term_Forecast,
                'fit_residual': Exp_FitResidual,
                'fit_full': Exp_FitFull}[args.fusion_mode]
    if args.task_name == 'short_term_forecast':
        return Exp_Short_Term_Forecast
    if args.task_name == 'imputation':
        return Exp_Imputation
    if args.task_name == 'anomaly_detection':
        return Exp_Anomaly_Detection
    if args.task_name == 'classification':
        return Exp_Classification
    return Exp_Long_Term_Forecast


def log_results(args, exp, setting, test_output):
    if args.task_name != 'long_term_forecast':
        return
    main_metrics = legacy_metrics(setting) if args.fusion_mode == 'legacy' else test_output
    # sigma of the train-split OT scaler, used to convert scaled metrics to original units.
    train_sigma = float(data_provider(args, 'test')[0].scaler.scale_[0])
    git = git_state()
    for metrics in [*getattr(exp, 'extra_records', []), main_metrics]:
        log_run(build_record(args, metrics, train_sigma, git), args.results_log)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    args = build_parser().parse_args()
    domain = re.search(r'/([^/]+)$', args.root_path).group(1)
    print("now running on domain {} model {} ".format(domain, args.model))
    finalize_args(args)
    fix_seed = args.seed
    print("Now using seed {}".format(fix_seed))
    seed_everything(fix_seed)
    args.use_gpu = True if torch.cuda.is_available() else False

    print(torch.cuda.is_available())

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)
    logger.info('fusion_mode=%s ablation_mode=%s w=%s exp_tag=%s',
                args.fusion_mode, args.ablation_mode, args.prompt_weight, args.exp_tag)

    if args.fusion_mode == 'legacy':
        # Must precede Exp construction: the patches replace callables the legacy exp looks up.
        apply_legacy_ablation(args.ablation_mode)
    Exp = select_exp(args)

    if args.is_training:
        for ii in range(args.itr):
            exp = Exp(args)  # set experiments
            setting = build_setting(args, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            test_output = exp.test(setting, test=1)
            log_results(args, exp, setting, test_output)
            torch.cuda.empty_cache()
    else:
        setting = build_setting(args, 0)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        test_output = exp.test(setting, test=1)
        log_results(args, exp, setting, test_output)

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
