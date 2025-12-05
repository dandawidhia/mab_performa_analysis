import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import beta
pd.options.mode.chained_assignment = None  # default='warn'

def try_div(a,b):
    try:
        return a/b
    except:
        return None

def cap_sample(value, dist_alpha, dist_beta):
    lower_bound = beta.ppf(0.005, dist_alpha, dist_beta)
    upper_bound = beta.ppf(0.995, dist_alpha, dist_beta)
    return np.clip(value, lower_bound, upper_bound)

def get_posterior_statistics_of_ratio(x):
    numerator_alpha = x['posterior_parameter_treatment'][0]
    numerator_beta = x['posterior_parameter_treatment'][1]
    denominator_alpha = x['posterior_parameter_control'][0]
    denominator_beta = x['posterior_parameter_control'][1]

    # Number of samples
    num_samples = 10000

    # Generate samples from the numerator and denominator beta distributions
    numerator_samples = np.random.beta(numerator_alpha, numerator_beta, size=num_samples)
    denominator_samples = np.random.beta(denominator_alpha, denominator_beta, size=num_samples)

    # Calculate the ratios
    ratios = numerator_samples / denominator_samples
    return [np.percentile(ratios,2.5),np.percentile(ratios,97.5),np.mean(ratios)]

def try_extract_from_list(x,pos):
    try:
        return x[pos]
    except:
        return None
def softmax(values,dividing_factor=1):
    temperature = np.median(values)/dividing_factor
    exp_values = np.exp((values - np.max(values)) / temperature)  # subtracting max for numerical stability
    probabilities = exp_values / np.sum(exp_values)
    return probabilities

class MultiArmedBandit:
    def __init__(self, df):
        self.df = df
        self.credible_intervals_df = None
    
    def calculate_credible_intervals(self, confidence_level=0.95):
        self.credible_intervals_df = self.df.copy()
        results = []
        # Iterate over each campaign
        campaigns = self.credible_intervals_df['campaign_unique_id'].unique()
        for campaign in campaigns:
            campaign_data = self.credible_intervals_df[self.credible_intervals_df['campaign_unique_id'] == campaign]

            # Iterate over each date
            dates = campaign_data['created_date'].unique()
            for created_date in dates:
                date_data = campaign_data[campaign_data['created_date'] == created_date]

                # Iterate over each arm
                arms = date_data['arm'].unique()
                for arm in arms:
                    arm_data = date_data[date_data['arm'] == arm]
                    total_count = arm_data['cumulative_count'].iloc[-1]
                    total_reward = arm_data['cumulative_reward'].iloc[-1]
                    conversion_rate = total_reward/total_count
                    # Alpha is the number of successes + 1 (for prior)
                    # Beta is the number of failures + 1 (for prior)
                    alpha = total_reward + 1
                    beta_value = total_count - total_reward + 1

                    # Calculate the credible interval
                    lower_bound = beta.ppf((1 - confidence_level) / 2, alpha, beta_value)
                    upper_bound = beta.ppf(1 - (1 - confidence_level) / 2, alpha, beta_value)

                    # Store results
                    results.append((campaign, created_date, arm, lower_bound, upper_bound))

        # Create a DataFrame
        self.credible_intervals_df = self.credible_intervals_df.merge(pd.DataFrame(results, columns=[
            'campaign_unique_id', 'created_date', 'arm', 'lower_bound', 'upper_bound']))
        return self.credible_intervals_df
    
    def plot_credible_intervals(self):
        if self.credible_intervals_df is None:
            self.calculate_credible_intervals()
            
        df_with_intervals = self.credible_intervals_df
        campaigns = df_with_intervals['campaign_unique_id'].unique()

        for campaign in campaigns:
            campaign_data = df_with_intervals[df_with_intervals['campaign_unique_id'] == campaign]
            arms = campaign_data['arm'].unique()

            plt.figure(figsize=(14, 7))
            plt.title(f'Credible Intervals Over Time for Campaign: {campaign}')
            plt.xlabel('Date')
            plt.ylabel('Conversion Rate')

            for arm in arms:
                arm_data = campaign_data[campaign_data['arm'] == arm]
                dates = arm_data['created_date']
                conversion_rates = arm_data['cumulative_conversion_rate']
                lower_bounds = arm_data['lower_bound']
                upper_bounds = arm_data['upper_bound']

                plt.plot(dates, conversion_rates, label=f'Arm {arm}', marker='o')
                plt.fill_between(dates, lower_bounds, upper_bounds, alpha=0.2)

            plt.legend()
            plt.grid(True)
            plt.show()
    def policy_thompson_sampling(self, 
                                 discount_factor=1, 
                                 num_samples=10000,
                                 softmax_postprocess_factor = 1,
                                method='A'):
        """
        Fungsi untuk menjalankan policy thompson sampling
        Args:
            discount_factor: 
                Seberapa besar emphasize untuk data yang terbaru, default=1 (Basic Thompson Sampling), rekomendasi agar lebih adaptif -> discount_factor = 0.99 (semakin kecil, maka akan semakin adaptif, namun informasi dari data lama akan terbuang) [Float di range 0 - 1]
            
            num_samples: 
                Berapa sample yang ingin diambil untuk pemilihan arm, semakin banyak akan mengurangi unsur randomness, namun akan memakan waktu komputasi yang lama. Default 10000 [Positive Integer]
            
            softmax_postprocess_factor:
                [Untuk metode C] semakin kecil maka akan semakin tinggi tingkat eksploitasi [Float di range 0 - inf]
            method:
                - A: Default Thompson Sampling, proporsi didapat dari winning count pada tiap sampling
                - B: Cumulative Thompson Sampling, proporsi didapat dari cumulative hasil sampling
                - C: Cumulative Thompson Sampling + Softmax Post Processing, dari cumulative hasil sampling, di proses dengan softmax formula untuk mengatur tingkat eksplorasi-eksploitasi
        """
        campaigns = self.df['campaign_unique_id'].unique() # Ambil list of campaign
        results = []
        sampled_probs_treatment_df = pd.DataFrame() # Empty dataframe for storing
        sampled_probs_control_df = pd.DataFrame() # Empty dataframe for storing
        for campaign in campaigns: # Iterate untuk setiap campaign

            sampled_probs_treatment_temp_df = pd.DataFrame() # Empty dataframe for storing
            sampled_probs_control_temp_df = pd.DataFrame() # Empty dataframe for storing

            campaign_data = self.df[self.df['campaign_unique_id'] == campaign] # Subset ke campaign yang di iterasi
            arms = campaign_data['arm'].unique() # Get unique arm
            arms_treatment = [x for x in arms if 'control' not in x.lower()] # Flag mana arm yang treatment
            arms_control = [x for x in arms if 'control' in x.lower()] # Mana yang kontrol

            no_control_flag = False # Flagging, Default=False (Default nya ada kontrol)
            
            # Buat dictionary arms_pair, untuk link pasangan masing-masing arms (ex: 30 Days - Treatment, dengan 30 Days - Control)
            if len(arms_control)>1: # Kalau control ada banyak, maka setiap arm di treatment akan di compare dengan arm di control
                arms_pair = dict(zip(arms_treatment, arms_control))
            elif len(arms_control)==1: # Kalau control cuma ada 1, berarti semua arm di treatment di compare ke control tersebut
                arms_pair = dict(zip(arms_treatment,[arms_control[-1]]*len(arms_treatment)))
            else:
                no_control_flag = True

            # Empty dictionary for storing
            arm_parameters_treatment = {}
            arm_parameters_control = {}
            arm_summary = {}

            for arm in arms_treatment: # Iterasi untuk setiap arm di treatment
                arm_data_treatment = campaign_data[campaign_data['arm'] == arm] # ambil row khusus arm tersebut
                arm_data_treatment['discounted_total_success'] = arm_data_treatment.apply(lambda x: (discount_factor**x['days_since_created_date'])*x['reward_count'],axis=1) # Hitung discounted total success
                arm_data_treatment['discounted_total_failure'] = arm_data_treatment.apply(lambda x: (discount_factor**x['days_since_created_date'])*(x['user_count']-x['reward_count']),axis=1) # Hitung discounted total failure (count percobaan - count sukses)
                user_count_treatment = arm_data_treatment['user_count'].sum() # Hitung latest user count
                reward_count_treatment = arm_data_treatment['reward_count'].sum() # Hitung latest reward_count
                discounted_user_count_treatment = arm_data_treatment['discounted_total_success'].sum() + arm_data_treatment['discounted_total_failure'].sum() # Hitung latest discounted user count
                discounted_reward_count_treatment = arm_data_treatment['discounted_total_success'].sum() # Hitung latest discounted user count
                
                # Posterior yang terbentuk akan berdistribusi Beta(Sukses+1, Gagal+1)
                alpha_treatment = arm_data_treatment['discounted_total_success'].sum() + 1 # Parameter untuk posterior
                beta_treatment = arm_data_treatment['discounted_total_failure'].sum() + 1 # Parameter untuk posterior
                arm_parameters_treatment[arm] = (alpha_treatment, beta_treatment) # Simpan ke dict

                if not no_control_flag: # Lakukan hal yang sama jika punya arm control (baik itu control per arm, ataupun 1 control untuk semua arm)
                    arm_data_control = campaign_data[campaign_data['arm'] == arms_pair[arm]]
                    arm_data_control['discounted_total_success'] = arm_data_control.apply(lambda x: (discount_factor**x['days_since_created_date'])*x['reward_count'],axis=1)
                    arm_data_control['discounted_total_failure'] = arm_data_control.apply(lambda x: (discount_factor**x['days_since_created_date'])*(x['user_count']-x['reward_count']),axis=1)
                    user_count_control = arm_data_control['user_count'].sum()
                    reward_count_control = arm_data_control['reward_count'].sum()
                    discounted_user_count_control = arm_data_control['discounted_total_success'].sum() + arm_data_treatment['discounted_total_failure'].sum() 
                    discounted_reward_count_control = arm_data_control['discounted_total_success'].sum() 
                    if discounted_reward_count_control == 0:
                        discounted_reward_count_control = (0.005)*discounted_user_count_control
                    alpha_control = discounted_reward_count_control + 1
                    beta_control = discounted_user_count_control - discounted_reward_count_control + 1
                    # alpha_control = arm_data_control['discounted_total_success'].sum() + 1
                    # beta_control = arm_data_control['discounted_total_failure'].sum() + 1
                    arm_parameters_control[arm] = (alpha_control, beta_control)
                    arm_summary[arm] = (user_count_treatment,reward_count_treatment,
                                        discounted_user_count_treatment, discounted_reward_count_treatment,
                                        user_count_control,reward_count_control,
                                        discounted_user_count_control, discounted_reward_count_control
                                   )
                else:
                    arm_summary[arm] = (user_count_treatment,reward_count_treatment,
                                        discounted_user_count_treatment, discounted_reward_count_treatment,
                                        1,1,1,1 # Placeholder
                                   )
                    arm_parameters_control[arm] = (1, 1) # Placeholder

            # dictionary untuk rekap pemenang
            arm_winning_count = {arm: 0 for arm in arms_treatment}
            cumulative_probs = {arm: 0 for arm in arms_treatment}
            proportions = {arm:0 for arm in arms_treatment}
            
            num_arms = len(arms_treatment)

            # Vectorized Beta Sampling for Treatment
            sampled_probs_treatment = pd.DataFrame(
                np.random.beta(
                    a=[arm_parameters_treatment[arm][0] for arm in arms_treatment],  # Alpha
                    b=[arm_parameters_treatment[arm][1] for arm in arms_treatment],  # Beta
                    size=(num_samples, num_arms)  # Generate all samples at once
                ), columns=arms_treatment
            )

            if not no_control_flag:
                # Vectorized Beta Sampling for Control
                sampled_probs_control = pd.DataFrame(
                    np.random.beta(
                        a=[arm_parameters_control[arm][0] for arm in arms_treatment],  # Alpha
                        b=[arm_parameters_control[arm][1] for arm in arms_treatment],  # Beta
                        size=(num_samples, num_arms)
                    ), columns=arms_treatment
                )

                # Compute sample ratios at once
                sampled_probs_ratio = sampled_probs_treatment / sampled_probs_control
            else:
                sampled_probs_ratio = sampled_probs_treatment
            # [Method A] Count arm wins (get max index per row)
            
                
            arm_winning_count = sampled_probs_ratio.idxmax(axis=1).value_counts().to_dict()

            # [Method B] Compute cumulative probabilities
            cumulative_probs = sampled_probs_ratio.sum().to_dict()   
            if method.upper()=='A':
                for arm in arms_treatment:
                    proportions[arm] = arm_winning_count[arm]/num_samples
            else: # Using Cumulative Probs
                if method.upper()=='B':
                    proportions = {key: value / sum(cumulative_probs.values()) for key, value in cumulative_probs.items()}
                elif method.upper()=='C': # Use Softmax Postprocess
                    proportions = dict(
                        zip(
                            list(cumulative_probs.keys()),
                            softmax(list(cumulative_probs.values()),dividing_factor=softmax_postprocess_factor)
                        )
                    )
                else:
                    print('please specify method')
                    return None
                
            # Store results
            for arm, proportion in proportions.items():
                results.append((campaign, no_control_flag, arm, arm_summary[arm], arm_parameters_treatment[arm], arm_parameters_control[arm], proportion))
        
        # Create a DataFrame
        recommendations_df = pd.DataFrame(results, columns=['campaign_unique_id', 'no_control_flag', 'arm', 'arm_summary','posterior_distribution_treatment','posterior_distribution_control',
                                                            'recommended_proportion'])
        recommendations_df['lower_bound_treatment'] = recommendations_df['posterior_distribution_treatment'].apply(lambda x:beta.ppf((1 - 0.95) / 2, x[0], x[1]))
        recommendations_df['upper_bound_treatment'] = recommendations_df['posterior_distribution_treatment'].apply(lambda x:beta.ppf(1 - (1 - 0.95) / 2, x[0], x[1]))
        recommendations_df['posterior_mean_treatment'] = recommendations_df['posterior_distribution_treatment'].apply(lambda x: x[0]/(x[0]+x[1]))

        recommendations_df['user_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[0])
        recommendations_df['reward_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[1])
        
        recommendations_df['discounted_user_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[2])
        recommendations_df['discounted_reward_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[3])
        
        recommendations_df['user_count_control'] = recommendations_df.apply(lambda x: try_extract_from_list(x['arm_summary'],4)if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['reward_count_control'] = recommendations_df.apply(lambda x: try_extract_from_list(x['arm_summary'],5)if (not x['no_control_flag']) else None,axis=1)
        
        recommendations_df['discounted_user_count_control'] = recommendations_df.apply(lambda x: try_extract_from_list(x['arm_summary'],6)if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['discounted_reward_count_control'] = recommendations_df.apply(lambda x: try_extract_from_list(x['arm_summary'],7)if (not x['no_control_flag']) else None,axis=1)

        recommendations_df['lower_bound_control'] = recommendations_df.apply(lambda x:beta.ppf((1 - 0.95) / 2, x['posterior_distribution_control'][0], x['posterior_distribution_control'][1]) if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['upper_bound_control'] = recommendations_df.apply(lambda x:beta.ppf(1 - (1 - 0.95) / 2, x['posterior_distribution_control'][0], x['posterior_distribution_control'][1]) if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['posterior_mean_control'] = recommendations_df.apply(lambda x: x['posterior_distribution_control'][0]/(x['posterior_distribution_control'][0]+x['posterior_distribution_control'][1]) if (not x['no_control_flag']) else None,axis=1)


        recommendations_df['posterior_parameter_treatment'] = recommendations_df['posterior_distribution_treatment'].apply(lambda x: x[:2])
        recommendations_df['conversion_rate_treatment'] = recommendations_df['reward_count_treatment']/recommendations_df['user_count_treatment']

        
        recommendations_df['posterior_parameter_control'] = recommendations_df.apply(lambda x: x['posterior_distribution_control'][:2] if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['conversion_rate_control'] = recommendations_df.apply(lambda x: x['reward_count_control']/x['user_count_control'] if (not x['no_control_flag']) else None,axis=1)

        
        recommendations_df['uplift'] = recommendations_df.apply(lambda x: try_div(x['conversion_rate_treatment'],x['conversion_rate_control']) if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['uplift_raw'] = recommendations_df.apply(lambda x: get_posterior_statistics_of_ratio(x) if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['uplift_posterior_lower_bound'] = recommendations_df.apply(lambda x: x['uplift_raw'][0] if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['uplift_posterior_upper_bound'] = recommendations_df.apply(lambda x: x['uplift_raw'][1] if (not x['no_control_flag']) else None,axis=1)
        recommendations_df['uplift_posterior_mean'] = recommendations_df.apply(lambda x: x['uplift_raw'][2] if (not x['no_control_flag']) else None,axis=1)
        recommendations_df = recommendations_df[['campaign_unique_id','arm','no_control_flag',
            'user_count_treatment','reward_count_treatment','conversion_rate_treatment',
                                'discounted_user_count_treatment','discounted_reward_count_treatment',                 'posterior_parameter_treatment','lower_bound_treatment','upper_bound_treatment','posterior_mean_treatment',
             'user_count_control','reward_count_control','conversion_rate_control',
                                                 'posterior_parameter_control','lower_bound_control','upper_bound_control','posterior_mean_control',
                                                 'uplift','uplift_posterior_lower_bound','uplift_posterior_upper_bound','uplift_posterior_mean','recommended_proportion']]
        recommendations_df['nama_segmen'] = recommendations_df.apply(
            lambda x: x['campaign_unique_id'].replace('{placeholder_arm}',x['arm']),axis=1)
            
        return recommendations_df
    
#     def policy_discounted_ucb(self, discount_factor=0.99, exploration_param=2.0,
#                               softmax_postprocess_factor=1, method='A'):
#         campaigns = self.df['campaign_unique_id'].unique()
#         results = []

#         for campaign in campaigns:
#             campaign_data = self.df[self.df['campaign_unique_id'] == campaign]
#             arms = campaign_data['arm'].unique()
#             arms_treatment = [x for x in arms if 'control' not in x.lower()]
#             arms_control   = [x for x in arms if 'control' in x.lower()]

#             # no_control_flag = False
#             # if len(arms_control) > 1:
#             #     arms_pair = dict(zip(arms_treatment, arms_control))
#             # elif len(arms_control) == 1:
#             #     arms_pair = dict(zip(arms_treatment, [arms_control[-1]] * len(arms_treatment)))
#             # else:
#             #     no_control_flag = True
#             no_control_flag = False
#             if len(arms_control) == 0:
#                 no_control_flag = True
#             else:
#                 # pilih satu control "global" (paling banyak user) untuk semua treatment
#                 ctrl_counts = (campaign_data[campaign_data['arm'].isin(arms_control)]
#                                .groupby('arm')['user_count'].sum())
#                 # kalau tie/NaN, ambil yang pertama
#                 control_for_all = ctrl_counts.idxmax() if not ctrl_counts.empty else arms_control[0]
#                 arms_pair = {t: control_for_all for t in arms_treatment}


#             arm_parameters_treatment = {}
#             arm_parameters_control   = {}
#             arm_summary              = {}
#             ucb_scores               = {}

#             # ---------- TREATMENT ----------
#             for arm in arms_treatment:
#                 arm_data_treatment = campaign_data[campaign_data['arm'] == arm].copy()
#                 arm_data_treatment['discounted_total_success'] = arm_data_treatment.apply(
#                     lambda x: (discount_factor ** x['days_since_created_date']) * x['reward_count'], axis=1)
#                 arm_data_treatment['discounted_total_failure'] = arm_data_treatment.apply(
#                     lambda x: (discount_factor ** x['days_since_created_date']) * (x['user_count'] - x['reward_count']), axis=1)

#                 user_count_treatment = arm_data_treatment['user_count'].sum()
#                 reward_count_treatment = arm_data_treatment['reward_count'].sum()
#                 discounted_user_count_treatment = (arm_data_treatment['discounted_total_success'].sum() +
#                                                    arm_data_treatment['discounted_total_failure'].sum())
#                 discounted_reward_count_treatment = arm_data_treatment['discounted_total_success'].sum()

#                 if discounted_user_count_treatment > 0:
#                     mean_reward = discounted_reward_count_treatment / discounted_user_count_treatment
#                     total_discounted_plays = campaign_data.groupby('arm').apply(
#                         lambda x: ((discount_factor ** x['days_since_created_date']) * x['user_count']).sum()
#                     ).sum()
#                     exploration_bonus = exploration_param * np.sqrt(
#                         np.log(total_discounted_plays + 1) / (discounted_user_count_treatment + 1)
#                     )
#                     ucb_score = mean_reward + exploration_bonus
#                 else:
#                     ucb_score = float('inf')

#                 ucb_scores[arm] = ucb_score
#                 alpha_treatment = discounted_reward_count_treatment + 1
#                 beta_treatment  = (discounted_user_count_treatment - discounted_reward_count_treatment) + 1
#                 arm_parameters_treatment[arm] = (alpha_treatment, beta_treatment)

#                 if not no_control_flag:
#                     c_arm = arms_pair.get(arm, control_for_all)  
#                     arm_data_control = campaign_data[campaign_data['arm'] == c_arm].copy()
#                     arm_data_control['discounted_total_success'] = arm_data_control.apply(
#                         lambda x: (discount_factor ** x['days_since_created_date']) * x['reward_count'], axis=1)
#                     arm_data_control['discounted_total_failure'] = arm_data_control.apply(
#                         lambda x: (discount_factor ** x['days_since_created_date']) * (x['user_count'] - x['reward_count']), axis=1)

#                     user_count_control = arm_data_control['user_count'].sum()
#                     reward_count_control = arm_data_control['reward_count'].sum()
#                     discounted_user_count_control = (arm_data_control['discounted_total_success'].sum() +
#                                                      arm_data_control['discounted_total_failure'].sum())
#                     discounted_reward_count_control = arm_data_control['discounted_total_success'].sum()
#                     if discounted_reward_count_control == 0:
#                         discounted_reward_count_control = 0.005 * max(discounted_user_count_control, 1)

#                     alpha_control = discounted_reward_count_control + 1
#                     beta_control  = (discounted_user_count_control - discounted_reward_count_control) + 1
#                     arm_parameters_control[arm] = (alpha_control, beta_control)

#                     # ringkasan untuk baris treatment
#                     arm_summary[arm] = (
#                         user_count_treatment, reward_count_treatment,
#                         discounted_user_count_treatment, discounted_reward_count_treatment,
#                         user_count_control, reward_count_control,
#                         discounted_user_count_control, discounted_reward_count_control
#                     )

#             # ---------- CONTROL: hitung skor & ikutkan sebagai kandidat ----------
#             if not no_control_flag:
#                 for c_arm in sorted(set(arms_control)):
#                     arm_data_control = campaign_data[campaign_data['arm'] == c_arm].copy()
#                     arm_data_control['discounted_total_success'] = arm_data_control.apply(
#                         lambda x: (discount_factor ** x['days_since_created_date']) * x['reward_count'], axis=1)
#                     arm_data_control['discounted_total_failure'] = arm_data_control.apply(
#                         lambda x: (discount_factor ** x['days_since_created_date']) * (x['user_count'] - x['reward_count']), axis=1)

#                     user_count_c  = arm_data_control['user_count'].sum()
#                     reward_count_c = arm_data_control['reward_count'].sum()
#                     disc_user_c   = arm_data_control['discounted_total_success'].sum() + arm_data_control['discounted_total_failure'].sum()
#                     disc_reward_c = arm_data_control['discounted_total_success'].sum()

#                     if disc_user_c > 0:
#                         mean_reward_c = disc_reward_c / disc_user_c
#                         total_discounted_plays = campaign_data.groupby('arm').apply(
#                             lambda x: ((discount_factor ** x['days_since_created_date']) * x['user_count']).sum()
#                         ).sum()
#                         exploration_bonus_c = exploration_param * np.sqrt(
#                             np.log(total_discounted_plays + 1) / (disc_user_c + 1)
#                         )
#                         ucb_score_c = mean_reward_c + exploration_bonus_c
#                     else:
#                         ucb_score_c = float('inf')

#                     ucb_scores[c_arm] = ucb_score_c
#                     # simpan param agar kolom2 bawah tetap terisi
#                     alpha_c = disc_reward_c + 1
#                     beta_c  = (disc_user_c - disc_reward_c) + 1
#                     arm_parameters_treatment[c_arm] = (alpha_c, beta_c)       # reuse field
#                     arm_parameters_control[c_arm]   = (1, 1)
#                     # untuk control row: isi ringkasan dirinya di kedua sisi
#                     arm_summary[c_arm] = (
#                         user_count_c, reward_count_c, disc_user_c, disc_reward_c,
#                         user_count_c, reward_count_c, disc_user_c, disc_reward_c
#                     )

#             # ---------- ALLOCATION ----------
#             candidate_arms = list(ucb_scores.keys())            # <- treatment + control
#             proportions = {}

#             if method.upper() == 'A':
#                 max_ucb, min_ucb = max(ucb_scores.values()), min(ucb_scores.values())
#                 if max_ucb == min_ucb:
#                     proportions = {arm: 1.0 / len(candidate_arms) for arm in candidate_arms}
#                 else:
#                     normalized = {arm: (ucb_scores[arm] - min_ucb) / (max_ucb - min_ucb + 1e-10)
#                                   for arm in candidate_arms}
#                     total = sum(normalized.values())
#                     proportions = {arm: normalized[arm] / total for arm in candidate_arms}
#             elif method.upper() == 'B':
#                 total_ucb = sum(ucb_scores.values())
#                 proportions = {arm: ucb_scores[arm] / total_ucb for arm in candidate_arms}
#             elif method.upper() == 'C':
#                 ucb_vals = [ucb_scores[a] for a in candidate_arms]
#                 probs = softmax(ucb_vals, dividing_factor=softmax_postprocess_factor)
#                 proportions = dict(zip(candidate_arms, probs))
#             else:
#                 raise ValueError("Unknown method")

#             # ---------- simpan hasil untuk semua kandidat ----------
#             for arm in candidate_arms:
#                 results.append((
#                     campaign, no_control_flag, arm, arm_summary[arm],
#                     arm_parameters_treatment[arm], arm_parameters_control.get(arm, (1, 1)),
#                     proportions[arm], ucb_scores[arm]
#                 ))

# #     def policy_discounted_ucb(self, 
# #                               discount_factor=0.99,
# #                               exploration_param=2.0,
# #                               softmax_postprocess_factor=1,
# #                               method='A'):
# #         """
# #         Fungsi untuk menjalankan policy Discounted Upper Confidence Bound (UCB)

# #         Args:
# #             discount_factor: 
# #                 Seberapa besar emphasize untuk data yang terbaru, default=0.99
# #                 Semakin kecil = lebih adaptif [Float di range 0-1]

# #             exploration_param:
# #                 Parameter eksplorasi (c dalam UCB formula), default=2.0
# #                 Semakin besar = lebih banyak eksplorasi [Float > 0]
# #                 Typical values: 1.0 (conservative) to 3.0 (aggressive exploration)

# #             softmax_postprocess_factor:
# #                 [Untuk metode C] Tingkat eksploitasi [Float di range 0-inf]

# #             method:
# #                 - A: UCB Score based allocation
# #                 - B: Proportional to UCB scores
# #                 - C: Softmax post-processing of UCB scores
# #         """
# #         campaigns = self.df['campaign_unique_id'].unique()
# #         results = []

# #         for campaign in campaigns:
# #             campaign_data = self.df[self.df['campaign_unique_id'] == campaign]
# #             arms = campaign_data['arm'].unique()
# #             arms_treatment = [x for x in arms if 'control' not in x.lower()]
# #             arms_control = [x for x in arms if 'control' in x.lower()]

# #             no_control_flag = False

# #             # Pair arms with controls
# #             if len(arms_control) > 1:
# #                 arms_pair = dict(zip(arms_treatment, arms_control))
# #             elif len(arms_control) == 1:
# #                 arms_pair = dict(zip(arms_treatment, [arms_control[-1]]*len(arms_treatment)))
# #             else:
# #                 no_control_flag = True

# #             # Storage dictionaries
# #             arm_parameters_treatment = {}
# #             arm_parameters_control = {}
# #             arm_summary = {}
# #             ucb_scores = {}

# #             for arm in arms_treatment:
# #                 # TREATMENT ARM
# #                 arm_data_treatment = campaign_data[campaign_data['arm'] == arm]

# #                 # Calculate discounted counts
# #                 arm_data_treatment['discounted_total_success'] = arm_data_treatment.apply(
# #                     lambda x: (discount_factor**x['days_since_created_date']) * x['reward_count'], 
# #                     axis=1
# #                 )
# #                 arm_data_treatment['discounted_total_failure'] = arm_data_treatment.apply(
# #                     lambda x: (discount_factor**x['days_since_created_date']) * (x['user_count'] - x['reward_count']), 
# #                     axis=1
# #                 )

# #                 # Aggregate metrics
# #                 user_count_treatment = arm_data_treatment['user_count'].sum()
# #                 reward_count_treatment = arm_data_treatment['reward_count'].sum()
# #                 discounted_user_count_treatment = (
# #                     arm_data_treatment['discounted_total_success'].sum() + 
# #                     arm_data_treatment['discounted_total_failure'].sum()
# #                 )
# #                 discounted_reward_count_treatment = arm_data_treatment['discounted_total_success'].sum()

# #                 # Calculate mean and confidence bound
# #                 if discounted_user_count_treatment > 0:
# #                     mean_reward = discounted_reward_count_treatment / discounted_user_count_treatment

# #                     # UCB Formula: mean + c * sqrt(ln(total_plays) / plays_arm)
# #                     total_discounted_plays = campaign_data.groupby('arm').apply(
# #                         lambda x: ((discount_factor**x['days_since_created_date']) * x['user_count']).sum()
# #                     ).sum()

# #                     if discounted_user_count_treatment > 0:
# #                         exploration_bonus = exploration_param * np.sqrt(
# #                             np.log(total_discounted_plays + 1) / (discounted_user_count_treatment + 1)
# #                         )
# #                     else:
# #                         exploration_bonus = float('inf')  # Unexplored arms get highest priority

# #                     ucb_score = mean_reward + exploration_bonus
# #                 else:
# #                     mean_reward = 0
# #                     exploration_bonus = float('inf')
# #                     ucb_score = float('inf')

# #                 ucb_scores[arm] = ucb_score

# #                 # Store parameters (for consistency with Thompson Sampling)
# #                 alpha_treatment = discounted_reward_count_treatment + 1
# #                 beta_treatment = (discounted_user_count_treatment - discounted_reward_count_treatment) + 1
# #                 arm_parameters_treatment[arm] = (alpha_treatment, beta_treatment)

# #                 # CONTROL ARM (if exists)
# #                 if not no_control_flag:
# #                     arm_data_control = campaign_data[campaign_data['arm'] == arms_pair[arm]]
# #                     arm_data_control['discounted_total_success'] = arm_data_control.apply(
# #                         lambda x: (discount_factor**x['days_since_created_date']) * x['reward_count'], 
# #                         axis=1
# #                     )
# #                     arm_data_control['discounted_total_failure'] = arm_data_control.apply(
# #                         lambda x: (discount_factor**x['days_since_created_date']) * (x['user_count'] - x['reward_count']), 
# #                         axis=1
# #                     )

# #                     user_count_control = arm_data_control['user_count'].sum()
# #                     reward_count_control = arm_data_control['reward_count'].sum()
# #                     discounted_user_count_control = (
# #                         arm_data_control['discounted_total_success'].sum() + 
# #                         arm_data_control['discounted_total_failure'].sum()
# #                     )
# #                     discounted_reward_count_control = arm_data_control['discounted_total_success'].sum()

# #                     if discounted_reward_count_control == 0:
# #                         discounted_reward_count_control = 0.005 * discounted_user_count_control

# #                     alpha_control = discounted_reward_count_control + 1
# #                     beta_control = (discounted_user_count_control - discounted_reward_count_control) + 1
# #                     arm_parameters_control[arm] = (alpha_control, beta_control)

# #                     arm_summary[arm] = (
# #                         user_count_treatment, reward_count_treatment,
# #                         discounted_user_count_treatment, discounted_reward_count_treatment,
# #                         user_count_control, reward_count_control,
# #                         discounted_user_count_control, discounted_reward_count_control
# #                     )
# #                 else:
# #                     arm_summary[arm] = (
# #                         user_count_treatment, reward_count_treatment,
# #                         discounted_user_count_treatment, discounted_reward_count_treatment,
# #                         1, 1, 1, 1  # Placeholder
# #                     )
# #                     arm_parameters_control[arm] = (1, 1)

# #             # ALLOCATION STRATEGY based on UCB scores
# #             proportions = {}

# #             if method.upper() == 'A':
# #                 # Method A: Winner-takes-more approach
# #                 # Arm with highest UCB gets most allocation
# #                 max_ucb = max(ucb_scores.values())
# #                 min_ucb = min(ucb_scores.values())

# #                 if max_ucb == min_ucb:
# #                     # Equal UCB scores -> equal proportions
# #                     for arm in arms_treatment:
# #                         proportions[arm] = 1.0 / len(arms_treatment)
# #                 else:
# #                     # Normalize UCB scores to [0,1] then use as weights
# #                     normalized_scores = {
# #                         arm: (score - min_ucb) / (max_ucb - min_ucb + 1e-10)
# #                         for arm, score in ucb_scores.items()
# #                     }
# #                     total = sum(normalized_scores.values())
# #                     proportions = {arm: score / total for arm, score in normalized_scores.items()}

# #             elif method.upper() == 'B':
# #                 # Method B: Proportional to UCB scores
# #                 total_ucb = sum(ucb_scores.values())
# #                 proportions = {arm: score / total_ucb for arm, score in ucb_scores.items()}

# #             elif method.upper() == 'C':
# #                 # Method C: Softmax on UCB scores
# #                 ucb_values = list(ucb_scores.values())
# #                 softmax_probs = softmax(ucb_values, dividing_factor=softmax_postprocess_factor)
# #                 proportions = dict(zip(ucb_scores.keys(), softmax_probs))

# #             else:
# #                 raise ValueError(f"Unknown method: {method}. Use 'A', 'B', or 'C'")

# #             # Store results
# #             for arm, proportion in proportions.items():
# #                 results.append((
# #                     campaign, no_control_flag, arm, arm_summary[arm], 
# #                     arm_parameters_treatment[arm], arm_parameters_control[arm], 
# #                     proportion, ucb_scores[arm]
# #                 ))

#         # Create DataFrame (similar structure to Thompson Sampling output)
#         recommendations_df = pd.DataFrame(results, columns=[
#             'campaign_unique_id', 'no_control_flag', 'arm', 'arm_summary',
#             'posterior_distribution_treatment', 'posterior_distribution_control',
#             'recommended_proportion', 'ucb_score'
#         ])

#         # Add detailed columns (same as Thompson Sampling for consistency)
#         recommendations_df['user_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[0])
#         recommendations_df['reward_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[1])
#         recommendations_df['discounted_user_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[2])
#         recommendations_df['discounted_reward_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[3])

#         recommendations_df['user_count_control'] = recommendations_df.apply(
#             lambda x: try_extract_from_list(x['arm_summary'], 4) if (not x['no_control_flag']) else None, axis=1
#         )
#         recommendations_df['reward_count_control'] = recommendations_df.apply(
#             lambda x: try_extract_from_list(x['arm_summary'], 5) if (not x['no_control_flag']) else None, axis=1
#         )

#         recommendations_df['conversion_rate_treatment'] = (
#             recommendations_df['reward_count_treatment'] / recommendations_df['user_count_treatment']
#         )
#         recommendations_df['conversion_rate_control'] = recommendations_df.apply(
#             lambda x: x['reward_count_control'] / x['user_count_control'] 
#             if (not x['no_control_flag'] and x['user_count_control'] > 0) else None, axis=1
#         )

#         recommendations_df['uplift'] = recommendations_df.apply(
#             lambda x: try_div(x['conversion_rate_treatment'], x['conversion_rate_control']) 
#             if (not x['no_control_flag']) else None, axis=1
#         )

#         recommendations_df['nama_segmen'] = recommendations_df.apply(
#             lambda x: x['campaign_unique_id'].replace('{placeholder_arm}', x['arm']), axis=1
#         )

#         # Select relevant columns
#         recommendations_df = recommendations_df[[
#             'campaign_unique_id', 'arm', 'no_control_flag',
#             'user_count_treatment', 'reward_count_treatment', 'conversion_rate_treatment',
#             'user_count_control', 'reward_count_control', 'conversion_rate_control',
#             'uplift', 'ucb_score', 'recommended_proportion', 'nama_segmen'
#         ]]

#         return recommendations_df

    def policy_discounted_ucb(
        self,
        discount_factor: float = 0.99,
        exploration_param: float = 2.0,
        softmax_postprocess_factor: float = 1,
        method: str = 'A',
    ):
        """
        Discounted UCB dengan pairing control yang robust + control ikut dipertimbangkan
        sebagai kandidat arm (bukan sekadar baseline pembanding).

        Output kolom disamakan dengan versi sebelumnya agar backward-compatible.
        """
        campaigns = self.df['campaign_unique_id'].unique()
        results = []

        for campaign in campaigns:
            campaign_data = self.df[self.df['campaign_unique_id'] == campaign].copy()

            # daftar arm
            arms = sorted(campaign_data['arm'].unique())
            arms_treatment = sorted([x for x in arms if 'control' not in x.lower()])
            arms_control   = sorted([x for x in arms if 'control' in x.lower()])

            # ----- PAIRING CONTROL (robust) -----
            no_control_flag = False
            control_for_all = None
            if len(arms_control) == 0:
                no_control_flag = True
                arms_pair = {}
            else:
                # pilih satu control "global" (yang user_count-nya paling besar) → dipakai untuk SEMUA treatment
                ctrl_counts = (campaign_data[campaign_data['arm'].isin(arms_control)]
                               .groupby('arm', dropna=False)['user_count'].sum().sort_values(ascending=False))
                control_for_all = ctrl_counts.index[0] if not ctrl_counts.empty else arms_control[0]
                arms_pair = {t: control_for_all for t in arms_treatment}

            # storage
            arm_parameters_treatment = {}   # (alpha, beta) untuk arm yang dievaluasi
            arm_parameters_control   = {}   # (alpha, beta) sisi control (jika ada)
            arm_summary              = {}   # tuple ringkasan agar dataframe bawahan tetap sama
            ucb_scores               = {}   # skor UCB semua kandidat (treatment + control)

            # ----- HELPER untuk hitung metrik terdiskon -----
            def discounted_counts(df_arm):
                d = df_arm.copy()
                d['discounted_total_success'] = (discount_factor ** d['days_since_created_date']) * d['reward_count']
                d['discounted_total_failure'] = (discount_factor ** d['days_since_created_date']) * (d['user_count'] - d['reward_count'])
                user_count   = float(d['user_count'].sum())
                reward_count = float(d['reward_count'].sum())
                disc_reward  = float(d['discounted_total_success'].sum())
                disc_user    = float(d['discounted_total_success'].sum() + d['discounted_total_failure'].sum())
                return user_count, reward_count, disc_user, disc_reward

            # total plays terdiskon (untuk log eksplorasi); +1 untuk stabilitas
            def total_discounted_plays_all():
                g = campaign_data.groupby('arm', dropna=False).apply(
                    lambda x: ((discount_factor ** x['days_since_created_date']) * x['user_count']).sum()
                )
                val = float(g.sum())
                return max(val, 0.0)

            total_disc_plays = total_discounted_plays_all()

            # ----- 1) HITUNG UNTUK TREATMENT -----
            for arm in arms_treatment:
                u_t, r_t, du_t, dr_t = discounted_counts(campaign_data[campaign_data['arm'] == arm])

                # skor UCB: mean + c * sqrt(log(T)/n)
                if du_t > 0:
                    mean_reward = dr_t / du_t
                    exploration_bonus = exploration_param * np.sqrt(np.log(total_disc_plays + 1.0) / (du_t + 1.0))
                    ucb_scores[arm] = float(mean_reward + exploration_bonus)
                else:
                    # belum pernah/zero → prioritaskan eksplorasi
                    ucb_scores[arm] = float('inf')

                # posterior param utk kompatibilitas tabel bawah
                alpha_t = dr_t + 1.0
                beta_t  = (du_t - dr_t) + 1.0
                arm_parameters_treatment[arm] = (alpha_t, beta_t)

                if not no_control_flag:
                    c_arm = arms_pair.get(arm, control_for_all)
                    u_c, r_c, du_c, dr_c = discounted_counts(campaign_data[campaign_data['arm'] == c_arm])

                    # smoothing minimal agar tidak 0
                    if du_c > 0 and dr_c == 0:
                        dr_c = 0.005 * du_c

                    alpha_c = dr_c + 1.0
                    beta_c  = (du_c - dr_c) + 1.0
                    arm_parameters_control[arm] = (alpha_c, beta_c)

                    arm_summary[arm] = (
                        u_t, r_t, du_t, dr_t,   # sisi treatment
                        u_c, r_c, du_c, dr_c    # sisi control (pasangan)
                    )
                else:
                    arm_parameters_control[arm] = (1.0, 1.0)  # placeholder
                    arm_summary[arm] = (u_t, r_t, du_t, dr_t, 1.0, 1.0, 1.0, 1.0)

            # ----- 2) JADIKAN CONTROL SEBAGAI KANDIDAT JUGA -----
            if not no_control_flag:
                for c_arm in arms_control:
                    u_c, r_c, du_c, dr_c = discounted_counts(campaign_data[campaign_data['arm'] == c_arm])

                    if du_c > 0:
                        mean_c = dr_c / du_c
                        exploration_bonus_c = exploration_param * np.sqrt(np.log(total_disc_plays + 1.0) / (du_c + 1.0))
                        ucb_scores[c_arm] = float(mean_c + exploration_bonus_c)
                    else:
                        ucb_scores[c_arm] = float('inf')

                    # supaya kolom bawah tetap terisi konsisten
                    alpha_c = dr_c + 1.0
                    beta_c  = (du_c - dr_c) + 1.0
                    arm_parameters_treatment[c_arm] = (alpha_c, beta_c)   # reuse field
                    arm_parameters_control[c_arm]   = (1.0, 1.0)          # tidak dibandingkan dengan kontrol lain
                    arm_summary[c_arm] = (
                        u_c, r_c, du_c, dr_c,   # isi sisi treatment dgn dirinya
                        u_c, r_c, du_c, dr_c    # sisi control juga dirinya (agar tidak None)
                    )

            # ----- 3) ALOKASI DARI SKOR UCB -----
            candidate_arms = list(ucb_scores.keys())
            if len(candidate_arms) == 0:
                continue

            proportions = {}
            if method.upper() == 'A':
                mx, mn = max(ucb_scores.values()), min(ucb_scores.values())
                if not np.isfinite(mx) or not np.isfinite(mn):  # kasus inf (arm belum pernah dimainkan)
                    # bagi rata saja
                    proportions = {a: 1.0 / len(candidate_arms) for a in candidate_arms}
                elif mx == mn:
                    proportions = {a: 1.0 / len(candidate_arms) for a in candidate_arms}
                else:
                    normalized = {a: (ucb_scores[a] - mn) / (mx - mn + 1e-12) for a in candidate_arms}
                    total_w   = sum(normalized.values()) or 1.0
                    proportions = {a: normalized[a] / total_w for a in candidate_arms}

            elif method.upper() == 'B':
                total_ucb = sum([v for v in ucb_scores.values() if np.isfinite(v)])
                total_ucb = total_ucb if total_ucb > 0 else float(len(candidate_arms))
                proportions = {a: (ucb_scores[a] if np.isfinite(ucb_scores[a]) else 1.0) / total_ucb
                               for a in candidate_arms}

            elif method.upper() == 'C':
                vals = [ucb_scores[a] if np.isfinite(ucb_scores[a]) else 0.0 for a in candidate_arms]
                temperature = (np.median(vals) or 1.0) / max(softmax_postprocess_factor, 1e-6)
                exps = np.exp((np.array(vals) - np.max(vals)) / max(temperature, 1e-6))
                probs = exps / max(exps.sum(), 1e-12)
                proportions = dict(zip(candidate_arms, probs))
            else:
                raise ValueError("Unknown method: use 'A', 'B', or 'C'")

            # ----- 4) SIMPAN HASIL UNTUK SEMUA KANDIDAT -----
            for arm in candidate_arms:
                results.append((
                    campaign,
                    no_control_flag,
                    arm,
                    arm_summary[arm],
                    arm_parameters_treatment[arm],
                    arm_parameters_control.get(arm, (1.0, 1.0)),
                    float(proportions[arm]),
                    float(ucb_scores[arm]),
                ))

        # ---- Bentuk DataFrame (kompatibel dgn versi lama) ----
        recommendations_df = pd.DataFrame(results, columns=[
            'campaign_unique_id', 'no_control_flag', 'arm', 'arm_summary',
            'posterior_distribution_treatment', 'posterior_distribution_control',
            'recommended_proportion', 'ucb_score'
        ])

        # detail kolom (sama seperti implementasi kamu)
        recommendations_df['user_count_treatment']              = recommendations_df['arm_summary'].apply(lambda x: x[0])
        recommendations_df['reward_count_treatment']            = recommendations_df['arm_summary'].apply(lambda x: x[1])
        recommendations_df['discounted_user_count_treatment']   = recommendations_df['arm_summary'].apply(lambda x: x[2])
        recommendations_df['discounted_reward_count_treatment'] = recommendations_df['arm_summary'].apply(lambda x: x[3])

        recommendations_df['user_count_control']     = recommendations_df['arm_summary'].apply(lambda x: x[4])
        recommendations_df['reward_count_control']   = recommendations_df['arm_summary'].apply(lambda x: x[5])
        recommendations_df['conversion_rate_treatment'] = (
            recommendations_df['reward_count_treatment'] / recommendations_df['user_count_treatment'].replace(0, np.nan)
        )
        recommendations_df['conversion_rate_control'] = (
            recommendations_df['reward_count_control'] / recommendations_df['user_count_control'].replace(0, np.nan)
        )

        # uplift informasi (opsional; biarkan NaN kalau tidak relevan)
        def _safe_div(a, b):
            return (a / b) if (pd.notnull(a) and pd.notnull(b) and b > 0) else np.nan
        recommendations_df['uplift'] = recommendations_df.apply(
            lambda x: _safe_div(x['conversion_rate_treatment'], x['conversion_rate_control']), axis=1
        )

        recommendations_df['nama_segmen'] = recommendations_df.apply(
            lambda x: x['campaign_unique_id'].replace('{placeholder_arm}', x['arm']),
            axis=1
        )

        # urutan kolom—kompatibel
        recommendations_df = recommendations_df[[
            'campaign_unique_id', 'arm', 'no_control_flag',
            'user_count_treatment', 'reward_count_treatment', 'conversion_rate_treatment',
            'user_count_control', 'reward_count_control', 'conversion_rate_control',
            'uplift', 'ucb_score', 'recommended_proportion', 'nama_segmen'
        ]]

        return recommendations_df
    
    def policy_discounted_ucb_uplift(
        self,
        discount_factor: float = 0.99,
        exploration_param: float = 2.0,
        softmax_postprocess_factor: float = 1.0,
        method: str = "A",
    ):
        """
        UCB berbasis UPLIFT (treatment vs control) dengan discounted counts.
        - Mengalokasikan HANYA ke treatment arms.
        - Control dipakai sebagai baseline perbandingan (bukan kandidat alokasi).
        - Output kolom kompatibel dengan pipeline kamu: ada CR_treatment/control, uplift, dll.
        """
        import numpy as np
        import pandas as pd

        df = self.df
        campaigns = df["campaign_unique_id"].unique()
        results = []

        # helper: discounted metrics untuk 1 arm
        def discounted_counts(d):
            d = d.copy()
            w = (discount_factor ** d["days_since_created_date"])
            disc_succ = (w * d["reward_count"]).sum()
            disc_fail = (w * (d["user_count"] - d["reward_count"])).sum()
            disc_user = disc_succ + disc_fail
            user = d["user_count"].sum()
            reward = d["reward_count"].sum()
            return float(user), float(reward), float(disc_user), float(disc_succ)

        # total discounted plays (untuk term log eksplorasi)
        def total_discounted_plays(campaign_data):
            g = campaign_data.groupby("arm", dropna=False).apply(
                lambda x: ((discount_factor ** x["days_since_created_date"]) * x["user_count"]).sum()
            )
            return float(g.sum())

        for campaign in campaigns:
            data = df[df["campaign_unique_id"] == campaign].copy()
            arms = sorted(data["arm"].unique())
            arms_t = [a for a in arms if "control" not in a.lower()]
            arms_c = [a for a in arms if "control" in a.lower()]

            no_control_flag = False
            if len(arms_c) == 0:
                # tanpa control, fallback: treat seperti UCB biasa (bagi rata/mean saja)
                no_control_flag = True
                continue  # atau boleh lanjut dengan placeholder; di sini kita skip supaya konsisten

            # pilih 1 control global dengan exposure terbesar
            ctrl_counts = (
                data[data["arm"].isin(arms_c)]
                .groupby("arm")["user_count"]
                .sum()
                .sort_values(ascending=False)
            )
            control_arm = ctrl_counts.index[0] if not ctrl_counts.empty else arms_c[0]

            total_disc = total_discounted_plays(data)

            # hitung statistik control sekali saja
            u_c, r_c, du_c, dr_c = discounted_counts(data[data["arm"] == control_arm])
            if du_c > 0 and dr_c == 0:
                # smoothing kecil agar mean_control tidak 0
                dr_c = 0.005 * du_c

            # mean & var terdiskon untuk control
            mean_c = (dr_c / du_c) if du_c > 0 else 0.0
            var_c  = (mean_c * (1 - mean_c) / max(du_c, 1.0)) if du_c > 0 else 0.0

            # skor UCB (uplift ratio) per TREATMENT
            ucb_scores = {}
            arm_params_t = {}
            arm_params_c = {}
            arm_summary  = {}

            for arm in arms_t:
                d_t = data[data["arm"] == arm]
                u_t, r_t, du_t, dr_t = discounted_counts(d_t)

                # posterior params (kompatibel)
                alpha_t = dr_t + 1.0
                beta_t  = (du_t - dr_t) + 1.0
                alpha_c = dr_c + 1.0
                beta_c  = (du_c - dr_c) + 1.0

                arm_params_t[arm] = (alpha_t, beta_t)
                arm_params_c[arm] = (alpha_c, beta_c)

                # mean & var untuk treatment
                mean_t = (dr_t / du_t) if du_t > 0 else 0.0
                var_t  = (mean_t * (1 - mean_t) / max(du_t, 1.0)) if du_t > 0 else 0.0

                # uplift ratio & var (delta method): R = T/C
                # Var(R) ≈ Var(T)/C^2 + (T^2 * Var(C))/C^4 (anggap independen)
                if mean_c <= 0:
                    # kalau control 0 (sangat jarang karena smoothing), jadikan tinggi agar dieksplor
                    ratio = 1.0 if mean_t == 0 else 10.0
                    var_R = 1.0
                else:
                    ratio = mean_t / mean_c
                    var_R = (var_t / (mean_c**2)) + ((mean_t**2) * var_c / (mean_c**4))

                # bonus eksplorasi: skala oleh ketidakpastian & eksposur treatment
                # mirip UCB: + c * sqrt( ln(T) / n_t ) , tapi di sini kita gabung dgn var_R
                bonus = exploration_param * np.sqrt(max(var_R, 1e-12)) * np.sqrt(
                    np.log(total_disc + 1.0) / (max(du_t, 1.0))
                )
                score = ratio + bonus if du_t > 0 else float("inf")

                ucb_scores[arm] = float(score)

                # summary (untuk kolom-kolom downstream)
                arm_summary[arm] = (
                    u_t, r_t, du_t, dr_t,  # treatment side
                    u_c, r_c, du_c, dr_c   # control side (global)
                )

            # konversi skor → proporsi
            if not ucb_scores:
                continue

            candidates = list(ucb_scores.keys())
            proportions = {}

            if method.upper() == "A":
                mx, mn = max(ucb_scores.values()), min(ucb_scores.values())
                if not np.isfinite(mx) or not np.isfinite(mn) or mx == mn:
                    proportions = {a: 1.0 / len(candidates) for a in candidates}
                else:
                    norm = {a: (ucb_scores[a] - mn) / (mx - mn + 1e-12) for a in candidates}
                    s = sum(norm.values()) or 1.0
                    proportions = {a: norm[a] / s for a in candidates}

            elif method.upper() == "B":
                s = sum(v for v in ucb_scores.values() if np.isfinite(v))
                s = s if s > 0 else float(len(candidates))
                proportions = {a: (ucb_scores[a] if np.isfinite(ucb_scores[a]) else 1.0) / s
                               for a in candidates}

            elif method.upper() == "C":
                vals = [ucb_scores[a] if np.isfinite(ucb_scores[a]) else 0.0 for a in candidates]
                temp = (np.median(vals) or 1.0) / max(softmax_postprocess_factor, 1e-6)
                exps = np.exp((np.array(vals) - np.max(vals)) / max(temp, 1e-6))
                probs = exps / max(exps.sum(), 1e-12)
                proportions = dict(zip(candidates, probs))

            else:
                raise ValueError("Unknown method (use 'A', 'B', or 'C')")

            # simpan hasil (hanya treatment)
            for arm in candidates:
                results.append(
                    (
                        campaign,
                        False,                  # no_control_flag (kita sudah punya control)
                        arm,
                        arm_summary[arm],
                        arm_params_t[arm],
                        arm_params_c[arm],
                        float(proportions[arm]),
                        float(ucb_scores[arm]),  # ucb_score uplift
                    )
                )

        # Bentuk dataframe (kompatibel)
        rec = pd.DataFrame(
            results,
            columns=[
                "campaign_unique_id", "no_control_flag", "arm", "arm_summary",
                "posterior_distribution_treatment", "posterior_distribution_control",
                "recommended_proportion", "ucb_score"
            ],
        )

        if rec.empty:
            return rec

        rec["user_count_treatment"]              = rec["arm_summary"].apply(lambda x: x[0])
        rec["reward_count_treatment"]            = rec["arm_summary"].apply(lambda x: x[1])
        rec["discounted_user_count_treatment"]   = rec["arm_summary"].apply(lambda x: x[2])
        rec["discounted_reward_count_treatment"] = rec["arm_summary"].apply(lambda x: x[3])

        rec["user_count_control"]   = rec["arm_summary"].apply(lambda x: x[4])
        rec["reward_count_control"] = rec["arm_summary"].apply(lambda x: x[5])

        rec["conversion_rate_treatment"] = (
            rec["reward_count_treatment"] / rec["user_count_treatment"].replace(0, np.nan)
        )
        rec["conversion_rate_control"] = (
            rec["reward_count_control"] / rec["user_count_control"].replace(0, np.nan)
        )

        def _safe_div(a, b):
            return (a / b) if (pd.notnull(a) and pd.notnull(b) and b > 0) else np.nan

        rec["uplift"] = rec.apply(
            lambda x: _safe_div(x["conversion_rate_treatment"], x["conversion_rate_control"]), axis=1
        )

        rec["nama_segmen"] = rec.apply(
            lambda x: x["campaign_unique_id"].replace("{placeholder_arm}", x["arm"]), axis=1
        )

        rec = rec[
            [
                "campaign_unique_id", "arm", "no_control_flag",
                "user_count_treatment", "reward_count_treatment", "conversion_rate_treatment",
                "user_count_control", "reward_count_control", "conversion_rate_control",
                "uplift", "ucb_score", "recommended_proportion", "nama_segmen",
            ]
        ]

        return rec



    def calculate_historical_proportions(self):
        # Calculate historical proportions
        self.credible_intervals_df = self.credible_intervals_df.sort_values(['campaign_unique_id','created_date','arm'])
        self.credible_intervals_df['historical_proportion'] = self.credible_intervals_df[self.credible_intervals_df['arm'].apply(lambda x: 'control' not in x.lower())].groupby(['campaign_unique_id', 'created_date'])['user_count'].apply(lambda x: x / float(x.sum()))

        return self.credible_intervals_df 
    def plot_proportions(self,recommendations_df,with_text=True):
        if self.credible_intervals_df is None:
            self.calculate_credible_intervals()
        if 'historical_proportions' not in self.credible_intervals_df.columns:
            self.calculate_historical_proportions()
        campaigns = self.credible_intervals_df['campaign_unique_id'].unique()
        for campaign in campaigns:
            print(campaign)
            campaign_data = self.credible_intervals_df[self.credible_intervals_df['campaign_unique_id'] == campaign]
            campaign_data = campaign_data[campaign_data['arm'].apply(lambda x: 'control' not in x.lower())]
            recommendation_data = recommendations_df[recommendations_df['campaign_unique_id']==campaign]
            arms = campaign_data['arm'].unique()
            temp_pivot = pd.pivot_table(campaign_data[['campaign_unique_id','created_date','arm','historical_proportion']],
                       index=['campaign_unique_id','created_date'],
                       columns='arm',
                       values='historical_proportion').reset_index()
            fig, axs = plt.subplots(1, 2, figsize=(16, 6),gridspec_kw={'width_ratios': [5, 1]},sharey=True)
            if len(temp_pivot)==1:
                min_date = temp_pivot['created_date'].min() - pd.Timedelta(days=1)
                max_date = temp_pivot['created_date'].max() + pd.Timedelta(days=1)
                padding_dates = pd.date_range(start=min_date, end=max_date)
                temp_pivot = temp_pivot.set_index('created_date').reindex(padding_dates)[arms]*100
                single_observation = temp_pivot.ffill().bfill().iloc[0]
                single_date = temp_pivot.index[1]
                temp_pivot = temp_pivot.fillna(single_observation)
                temp_pivot.plot(kind='area', stacked=True, alpha=0.7, ax=axs[0])

                axs[0].set_xticks([pd.Timestamp(single_date)], [single_date.strftime("%Y-%m-%d")],rotation=45)
                axs[0].set_xlim(min_date, max_date)
                counter=0
                if with_text:
                    for date, values in temp_pivot.iterrows():
                        y = 0
                        if counter==1:
                            for col, value in values.items():
                                try:
                                    axs[0].text(x=date, y=y + value / 2, s=f'{value:.2f}%', ha='left', va='center', fontsize=8, color='black')
                                except:
                                    continue
                                y += value
                        counter=counter+1
            else:
                temp_pivot = temp_pivot.set_index('created_date')[arms]*100
                temp_pivot.plot(kind='area', stacked=True, alpha=0.7, ax=axs[0])
                axs[0].set_xticks(temp_pivot.index)
                axs[0].set_xticklabels(temp_pivot.index.strftime('%Y-%m-%d'), rotation=45)
                if with_text:
                    for date, values in temp_pivot.iterrows():
                        y = 0
                        for col, value in values.items():
                            try:
                                axs[0].text(x=date, y=y + value / 2, s=f'{value:.1f}%', ha='left', va='center', fontsize=8, rotation=45, color='black')
                            except:
                                continue
                            y += value

            axs[0].set_title(f'Historical Proportions for Campaign: {campaign}')
            axs[0].set_xlabel('Date')
            axs[0].set_ylabel('Proportion')

            # For the bandit Recommendation
            latest_date = temp_pivot.index[-1] + pd.DateOffset(days=1)
            min_date = latest_date - pd.Timedelta(days=1)
            max_date = latest_date + pd.Timedelta(days=1)
            padding_dates = pd.date_range(start=min_date, end=max_date)
            temp_pivot = pd.pivot_table(recommendation_data[['campaign_unique_id','arm','recommended_proportion']],
                       index=['campaign_unique_id'],
                       columns='arm',
                       values='recommended_proportion').reset_index()
            temp_pivot['created_date'] = latest_date 
            temp_pivot = temp_pivot.set_index('created_date').reindex(padding_dates)[arms]*100
            single_observation = temp_pivot.ffill().bfill().iloc[0]
            single_date = temp_pivot.index[1]
            temp_pivot = temp_pivot.fillna(single_observation)
            temp_pivot.plot(kind='area', stacked=True, alpha=0.7, ax=axs[1])
            counter=0
            for date, values in temp_pivot.iterrows():
                y = 0
                if counter==1:
                    for col, value in values.items():
                        try:
                            axs[1].text(x=date, y=y + value / 2, s=f'{value:.1f}%', ha='left', va='center', fontsize=8, rotation=45, color='black')
                        except:
                            continue
                        y += value
                counter=counter+1

            axs[1].set_title(f'Recommended Next Proportions for Campaign: {campaign}')
            axs[1].set_ylabel('Proportion')
            plt.subplots_adjust(wspace=0)
            axs[1].set_xticks([],[])
            axs[1].set_xticklabels([])
            axs[1].tick_params(axis='x', labelbottom=False)
            plt.show()