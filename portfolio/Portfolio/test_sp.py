from Trainer.PO_modelsSP import *
from Trainer.EbR_models import *
from Table2 import *
import pandas as pd
import shutil
from pytorch_lightning.callbacks import ModelCheckpoint 
import random
from pytorch_lightning import loggers as pl_loggers
from Trainer.data_utils import datawrapper, ShortestPathDataModule
torch.use_deterministic_algorithms(True)
import argparse
from argparse import Namespace
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from distutils.util import strtobool
from Trainer.optimizer_module import gurobi_portfolio_solver
import json
import os

class normalized_network(nn.Module):
    def __init__(self):
        super().__init__()
        # self.batchnorm = nn.BatchNorm1d(5)
        self.fc = nn.Linear(5,50)

    def forward(self, x):
        # x = self.batchnorm(x)
        x = self.fc(x)
        return F.normalize(x, p=1,dim = 1)


# FACTORIES, not instances. These used to be three module-level modules built at
# import time, and the seed loop handed the SAME object to every seed:
#
#     nonorm_net = nn.Linear(5, 50)                  # drawn at import
#     ...
#     for seed in ...:
#         seed_all(seed)
#         net = network_dict[network_name]            # the same object
#
# Two things followed. The initial weights were drawn before seed_all, so the
# seed did not determine them; and baseline.__init__ does `self.net = net` with
# no copy, so seed 1 began from the weights seed 0 finished with -- the seeds
# were one chain, not three independent runs, and every +- across them was
# measuring that chain. Calling a factory after seed_all gives each seed its own
# network from its own seed.
network_dict = {
    "nonorm": lambda: nn.Linear(5, 50),
    "batchnorm": lambda: nn.Sequential(nn.BatchNorm1d(5), nn.Linear(5, 50)),
    "l1norm": lambda: normalized_network(),
}

parser = argparse.ArgumentParser()

parser.add_argument("--N", type=int, help="Dataset size", default= 1000, required= False)
parser.add_argument("--noise", type= int, help="noise halfwidth paraemter", default= 1, required= False)
parser.add_argument("--deg", type=int, help="degree of misspecifaction", default= 1000, required= False)

parser.add_argument("--model", type=str, help="name of the model", default= "", required= False)
parser.add_argument("--loss", type= str, help="loss", default= "", required=False)
parser.add_argument("--net", type=str, help="Type of Model Archietcture, one of: nonorm, batchnorm,l1norm", default= "nonorm", required= False)

parser.add_argument("--lr", type=float, help="learning rate", default= 1e-3, required=False)
parser.add_argument("--batch_size", type=int, help="batch size", default= 128, required=False)
parser.add_argument("--max_epochs", type=int, help="maximum number of epochs", default= 30, required=False)
parser.add_argument("--l1_weight", type=float, help="Weight of L1 regularization", default= 1e-5, required=False)


parser.add_argument("--lambda_val", type=float, help="interpolaton parameter blackbox", default= 1., required=False)
parser.add_argument("--sigma", type=float, help="DPO FY noise parameter", default= 1., required=False)
parser.add_argument("--num_samples", type=int, help="number of samples FY", default= 1, required=False)

parser.add_argument("--temperature", type=float, help="input and target noise temperature parameter", default= 1., required=False)
parser.add_argument("--nb_iterations", type=int, help="number of iterations", default= 1, required=False)
parser.add_argument("--k", type=int, help="parameter k", default= 10, required=False)
parser.add_argument("--nb_samples", type=int, help="Number of samples paprameter", default= 1, required=False)
parser.add_argument("--beta", type=float, help="parameter lambda of IMLE", default= 10., required=False)


parser.add_argument("--mu", type=float, help="Regularization parameter DCOL & QPTL", default= 10., required=False)
parser.add_argument("--regularizer", type=str, help="Types of Regularization", default= 'quadratic', required=False)
parser.add_argument("--thr", type=float, help="threshold parameter", default= 1e-6)
parser.add_argument("--damping", type=float, help="damping parameter", default= 1e-8)
parser.add_argument("--diffKKT",  action='store_true', help="Whether KKT or HSD ",  required=False)

parser.add_argument("--tau", type=float, help="parameter of rankwise losses", default= 1e-8)
parser.add_argument("--growth", type=float, help="growth parameter of rankwise losses", default= 0.05)

parser.add_argument('--scheduler', dest='scheduler',  type=lambda x: bool(strtobool(x)))

class _Sentinel:
    pass
sentinel = _Sentinel()
def seed_all(seed):
    print("[ Using Seed : ", seed, " ]")

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
parser.add_argument("--data-root", default=".",
                    help="root holding <Problem>/<datadir> inputs; CWD-independent")
parser.add_argument("--runs-root", default=".",
                    help="root for config.json + Rslt/LearningCurve/ckpt/logs outputs")
_cli, _ = parser.parse_known_args()

# Load parameter sets from JSON (under --runs-root, written per-cell by the sweep).
with open(os.path.join(_cli.runs_root, "config.json"), "r") as json_file:
    parameter_sets = json.load(json_file)


_written = set()


def write_rows(df, path):
    """Write df to path, REPLACING what a previous run of this script left there.

    Every csv here used to be opened with mode 'a', so re-running a cell stacked
    the new seeds on top of the old rows instead of replacing them: at
    PREDOPT_NSEED=3 a twice-run cell read n=6 and its mean was a mixture of two
    runs, not a 3-seed mean. That is not hypothetical -- four deg1 EbR-LP cells
    carried n=6 with every seed duplicated. Re-runs are normal, not
    exceptional: the sweep re-queues any cell whose done-marker is missing, and a
    cancelled or timed-out job leaves a partial csv behind.

    Truncating on the FIRST write of a path in THIS process, rather than on every
    write, keeps the one case the append mode was there for: a config.json can
    hold several parameter sets that legitimately share one output file (the same
    model at several deg values all write <Model>.csv), and those rows must still
    accumulate within a single run.
    """
    mode = "a" if path in _written else "w"
    _written.add(path)
    with open(path, mode) as f:
        df.to_csv(f, header=f.tell() == 0)


for parameters in parameter_sets:
    
    Args = argparse.Namespace(**parameters)
    args = parser.parse_args(namespace=Args)
    argument_dict = vars(args)
    # print(argument_dict)
    
    sentinel = _Sentinel()
    
    explicit_keys = {key: sentinel if key not in parameters else parameters[key] for key in argument_dict}
    sentinel_ns = Namespace(**explicit_keys)
    parser.parse_args(namespace=sentinel_ns)
    explicit = {key:value for key, value in vars(sentinel_ns).items() if value is not sentinel }
    # print ("EXPLICIT",  explicit)
    get_class = lambda x: globals()[x]
    modelcls = get_class(argument_dict['model'])
    modelname = argument_dict.pop('model')
    network_name = argument_dict.pop('net')

    N = argument_dict.pop('N')
    noise = argument_dict.pop('noise')
    deg = argument_dict.pop('deg')


    torch.use_deterministic_algorithms(True)


    ################## Define the outputfile
    _R = args.runs_root
    outputfile = os.path.join(_R, "Rslt", "{}{}.csv".format(modelname,args.loss))
    regretfile = os.path.join(_R, "Rslt", "{}{}Regret.csv".format(modelname,args.loss))
    ckpt_dir =  os.path.join(_R, "ckpt_dir", "{}{}".format(modelname, args.loss)) + os.sep
    log_dir = os.path.join(_R, "lightning_logs", "{}{}".format(modelname, args.loss)) + os.sep
    learning_curve_datafile = os.path.join(_R, "LearningCurve", "{}_".format(modelname)+"_".join( ["{}_{}".format(k,v) for k,v  in explicit.items() if k not in ("data_root", "runs_root")] )+".csv")


    ################## DataReading
    # Inputs at <data-root>/Portfolio/SyntheticPortfolioData (default . = repo).
    _SD = os.path.join(args.data_root, "Portfolio", "SyntheticPortfolioData")
    Train_dfx= pd.read_csv(os.path.join(_SD, "TraindataX_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None)
    Train_dfy= pd.read_csv(os.path.join(_SD, "Traindatay_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None,)
    x_train =  Train_dfx.T.values.astype(np.float32)
    y_train = Train_dfy.T.values.astype(np.float32)

    Validation_dfx= pd.read_csv(os.path.join(_SD, "ValidationdataX_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None)
    Validation_dfy= pd.read_csv(os.path.join(_SD, "Validationdatay_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None,)
    x_valid =  Validation_dfx.T.values.astype(np.float32)
    y_valid = Validation_dfy.T.values.astype(np.float32)

    Test_dfx= pd.read_csv(os.path.join(_SD, "TestdataX_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None)
    Test_dfy= pd.read_csv(os.path.join(_SD, "Testdatay_N_{}_noise_{}_deg_{}.csv".format(N,noise,deg)),header=None,)
    x_test =  Test_dfx.T.values.astype(np.float32)
    y_test = Test_dfy.T.values.astype(np.float32)
    data =  np.load(os.path.join(_SD, 'GammaSigma_N_{}_noise_{}_deg_{}.npz'.format(N,noise,deg)))
    cov = data['sigma']
    gamma = data['gamma']
    portfolio_solver = gurobi_portfolio_solver(cov= cov, gamma=gamma)


    train_df =  datawrapper( x_train,y_train, solver=portfolio_solver )
    valid_df =  datawrapper( x_valid,y_valid, solver=portfolio_solver)
    test_df =  datawrapper( x_test,y_test, solver=portfolio_solver)
    shutil.rmtree(log_dir,ignore_errors=True)

    for seed in range(int(os.environ.get("PREDOPT_NSEED","10"))):
        seed_all(seed)

        g = torch.Generator()
        g.manual_seed(seed)
        data = ShortestPathDataModule(train_df, valid_df, test_df, generator=g, num_workers=4)
        net = network_dict[network_name]()   # a fresh network, drawn from THIS seed


        shutil.rmtree(ckpt_dir,ignore_errors=True)
        checkpoint_callback = ModelCheckpoint(
            # LAST EPOCH ON PURPOSE, and upstream predopt-benchmarks does the
            # same (its monitor is commented out too, verified by fetch
            # 2026-08-18). Turning the monitor on was tried and REVERTED: the two
            # arms are claimed to compute the same gradient, so they should reach
            # the same number at whichever epoch you score. If best-epoch scoring
            # changes the answer, the arms behaved differently late in training,
            # and that asymmetry is the FINDING -- selecting it away hides it.
            # Measured on row 3 deg16 lr0.05: both arms reach the same best
            # val_regret (EbR 6.73e-5, vendor 6.80e-5) and only the EbR arm then
            # degrades, last/min = 49, 83, 124 on three of five seeds.
            # monitor="val_regret",mode="min",
            dirpath=ckpt_dir, 
            filename="model-{epoch:02d}-{val_loss:.2f}",
        )
        
        
        tb_logger = pl_loggers.TensorBoardLogger(save_dir= log_dir, version=seed)
        trainer = pl.Trainer(max_epochs= argument_dict['max_epochs'], callbacks=[checkpoint_callback],  min_epochs=5, logger=tb_logger)
        if modelname=="CachingPO":
            init_cache = batch_solve(portfolio_solver, torch.from_numpy(y_train),relaxation =False)
            model = modelcls(exact_solver = portfolio_solver, cov=cov, gamma=gamma,  net= net,seed=seed, init_cache=init_cache, **argument_dict)
        else:
            model = modelcls(exact_solver = portfolio_solver, cov=cov, gamma=gamma, net= net ,seed=seed, **argument_dict)


        validresult = trainer.validate(model,datamodule=data)
        trainer.fit(model, datamodule=data)
        
        best_model_path = checkpoint_callback.best_model_path
        if modelname=="CachingPO":
            init_cache = batch_solve(portfolio_solver, torch.from_numpy(y_train),relaxation =False)
            model = modelcls.load_from_checkpoint(best_model_path,  exact_solver = portfolio_solver, cov=cov, gamma=gamma,  seed=seed, net= net, init_cache=init_cache, **argument_dict)
        else:
            model = modelcls.load_from_checkpoint(best_model_path,   exact_solver = portfolio_solver, cov=cov, gamma=gamma,  net= net,seed=seed, **argument_dict)


        y_pred = model(torch.from_numpy(x_test).float()).squeeze()
        sol_test =  batch_solve(portfolio_solver, torch.from_numpy(y_test).float())
        regret_list_data = regret_list(portfolio_solver, y_pred, torch.from_numpy(y_test).float(), sol_test)

        df = pd.DataFrame({"regret":regret_list_data})
        df.index.name='instance'
        df['seed'] =seed
        for k,v in explicit.items():
            df[k] = v
        write_rows(df, regretfile)


        ##### Summary
        validresult = trainer.validate(model,datamodule=data)
        testresult = trainer.test(model, datamodule=data)
        df = pd.DataFrame({**testresult[0], **validresult[0]},index=[0])    
        df['seed'] =seed
        for k,v in explicit.items():
            df[k] = v
        write_rows(df, outputfile)
    ###############################  Save  Learning Curve Data ########
    import os
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    parent_dir=   log_dir+"lightning_logs/"
    version_dirs = [os.path.join(parent_dir,v) for v in os.listdir(parent_dir)]

    walltimes = []
    steps = []
    regrets= []
    mses = []
    for logs in version_dirs:
        event_accumulator = EventAccumulator(logs)
        event_accumulator.Reload()

        events = event_accumulator.Scalars("val_abs_regret")
        walltimes.extend( [x.wall_time for x in events])
        steps.extend([x.step for x in events])
        regrets.extend([x.value for x in events])
        events = event_accumulator.Scalars("val_mse")
        mses.extend([x.value for x in events])

    df = pd.DataFrame({"step": steps,'wall_time':walltimes,  "val_abs_regret": regrets,
    "val_mse": mses })
    for k,v in explicit.items():
        df[k] = v
    write_rows(df, learning_curve_datafile)
