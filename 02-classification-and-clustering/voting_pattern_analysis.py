import pandas as pd
import xmltodict
from urllib.request import urlopen
import time
import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2_contingency
from sklearn.cluster import AgglomerativeClustering
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import rand_score, adjusted_mutual_info_score, silhouette_score

# Create a directory to store results
os.makedirs('voting_data', exist_ok=True)

# List to store all years' data
all_data = []

# Loop through years from 2010 to 2024
for year in range(2010, 2025):
    print(f"Processing year {year}...")

    try:
        # Update the URL with current year
        with urlopen(f'https://clerk.house.gov/evs/{year}/roll071.xml') as url:
            raw = xmltodict.parse(url.read())

        # Extract vote data
        data = []
        recorded_votes = raw['rollcall-vote']['vote-data']['recorded-vote']

        # Get vote metadata
        vote_metadata = {
            'year': year,
            'congress': raw['rollcall-vote'].get('congress', ''),
            'session': raw['rollcall-vote'].get('session', ''),
            'roll-call': raw['rollcall-vote'].get('roll-call', ''),
            'vote-question': raw['rollcall-vote'].get('vote-question', ''),
            'vote-type': raw['rollcall-vote'].get('vote-type', ''),
            'vote-result': raw['rollcall-vote'].get('vote-result', ''),
            'action-date': raw['rollcall-vote'].get('action-date', ''),
        }

        print(f"  Found roll call vote #{vote_metadata['roll-call']} from {vote_metadata['action-date']}")

        for vote_record in recorded_votes:
            legislator = vote_record['legislator']

            # Get name from available fields in the XML
            name = ''
            if isinstance(legislator, dict):
                # Try different potential name fields
                if '@sort-field' in legislator:
                    name = legislator['@sort-field']
                elif '#text' in legislator:
                    name = legislator['#text']
                elif '@unaccented-name' in legislator:
                    name = legislator['@unaccented-name']

            record = {
                "name": name,
                "party": legislator.get('@party', ''),
                "state": legislator.get('@state', ''),
                "vote": vote_record.get('vote', ''),
                "year": year
            }
            data.append(record)

        # Create DataFrame for this year
        year_df = pd.DataFrame(data)

        # Add year's data to overall list
        all_data.append(year_df)

        # Display summary statistics
        print(f"  Total votes: {len(year_df)}")
        print(f"  Vote breakdown: {year_df['vote'].value_counts().to_dict()}")
        print(f"  Party breakdown: {year_df['party'].value_counts().to_dict()}")

        # Party-vote cross-tabulation
        party_vote = pd.crosstab(year_df['party'], year_df['vote'])
        print(f"  Party-vote breakdown:")
        print(party_vote)

        # R vs D specific breakdown
        major_parties = ['R', 'D']
        if all(party in year_df['party'].unique() for party in major_parties):
            rd_vote = party_vote.loc[major_parties]
            print(f"\n  R vs D vote breakdown for {year}:")
            print(rd_vote)

            # Percentage within each party
            rd_vote_pct = pd.crosstab(
                year_df[year_df['party'].isin(major_parties)]['party'],
                year_df[year_df['party'].isin(major_parties)]['vote'],
                normalize='index'
            ) * 100
            print(f"\n  R vs D vote percentage for {year}:")
            print(rd_vote_pct.round(2))

        # Brief pause to avoid overwhelming the server
        time.sleep(1)

    except Exception as e:
        print(f"  Error processing {year}: {e}")

# Combine all data into a single DataFrame
if all_data:
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\nCombined dataset: {len(combined_df)} votes across {len(all_data)} years")

    # Save only the combined data file
    combined_df.to_csv('voting_data/house_votes_2010_2024_roll71.csv', index=False)

    # --- Comprehensive party vote analysis ---
    print("\n\n=== COMPREHENSIVE PARTY VOTE ANALYSIS ===")

    # Overall party-vote patterns across all years
    print("\n1. Overall party vote patterns:")
    all_years_party_vote = pd.crosstab(combined_df['party'], combined_df['vote'])
    print(all_years_party_vote)

    # Party vote breakdown by year
    print("\n2. Party vote patterns by year:")
    year_party_vote = pd.crosstab([combined_df['year'], combined_df['party']], combined_df['vote'])
    print(year_party_vote)

    # R vs D specific analysis
    print("\n3. R vs D vote comparison across all years:")
    major_parties = ['R', 'D']
    rd_df = combined_df[combined_df['party'].isin(major_parties)]

    # Raw counts
    rd_votes = pd.crosstab(rd_df['party'], rd_df['vote'])
    print(rd_votes)

    # Percentages within party
    rd_pct = pd.crosstab(rd_df['party'], rd_df['vote'], normalize='index') * 100
    print("\nPercentage breakdown within each party:")
    print(rd_pct.round(2))

    # Yearly trend for R vs D
    print("\n4. R vs D voting trends by year:")
    rd_yearly = pd.crosstab([rd_df['year'], rd_df['party']], rd_df['vote'])
    print(rd_yearly)

    # Percentage trends by year and party
    print("\n5. Percentage breakdown by year and party:")
    years = combined_df['year'].unique()

    for year in years:
        year_data = rd_df[rd_df['year'] == year]
        if len(year_data) > 0:
            year_pct = pd.crosstab(year_data['party'], year_data['vote'], normalize='index') * 100
            print(f"\nYear {year}:")
            print(year_pct.round(2))

    # Create visualization
    try:
        # Prepare data for visualization
        party_yearly_data = []

        for year in years:
            year_data = rd_df[rd_df['year'] == year]
            if len(year_data) > 0:
                for party in major_parties:
                    party_data = year_data[year_data['party'] == party]
                    if len(party_data) > 0:
                        vote_counts = party_data['vote'].value_counts(normalize=True) * 100
                        for vote_type, percentage in vote_counts.items():
                            party_yearly_data.append({
                                'Year': year,
                                'Party': party,
                                'Vote': vote_type,
                                'Percentage': percentage
                            })

        vote_trends_df = pd.DataFrame(party_yearly_data)

        # Save the trends data
        vote_trends_df.to_csv('voting_data/rd_vote_trends_2010_2024.csv', index=False)
        print("\nR vs D voting trends saved to 'voting_data/rd_vote_trends_2010_2024.csv'")

        # Plot the trends
        plt.figure(figsize=(15, 10))

        for party in major_parties:
            party_data = vote_trends_df[vote_trends_df['Party'] == party]

            # Get the most common vote types
            main_votes = party_data['Vote'].value_counts().index[:3]

            for vote in main_votes:
                vote_data = party_data[party_data['Vote'] == vote]
                if not vote_data.empty:
                    plt.plot(
                        vote_data['Year'],
                        vote_data['Percentage'],
                        marker='o',
                        label=f"{party} - {vote}"
                    )

        plt.title('Voting Trends by Party (R vs D) 2010-2024')
        plt.xlabel('Year')
        plt.ylabel('Percentage within Party')
        plt.legend()
        plt.grid(True)
        plt.savefig('voting_data/rd_voting_trends.png')
        print("Voting trends visualization saved to 'voting_data/rd_voting_trends.png'")

    except Exception as e:
        print(f"Error creating visualization: {e}")

else:
    print("No data was successfully collected.")


def get_party_vote_agreement(year):
    """
    Demokratlar ve Cumhuriyetçiler arasındaki oy uyum modellerini gösteren 2x2 tablo oluşturur.

    Args:
        year (int): Oy kullanma modellerini analiz edilecek yıl

    Returns:
        pd.DataFrame: Partiler arası uyum sayılarını gösteren 2x2 DataFrame
    """
    try:
        # Get the data for the specified year from the in-memory combined dataset
        if 'combined_df' in globals():
            year_df = globals()['combined_df'][globals()['combined_df']['year'] == year]
        else:
            print(f"No data available for year {year}")
            return pd.DataFrame({
                "Agreement with": ["Democrats", "Republicans"],
                "Democrats": [0, 0],
                "Republicans": [0, 0]
            }).set_index("Agreement with")

        # Sadece Demokratlar ve Cumhuriyetçiler için filtrele
        rd_df = year_df[year_df['party'].isin(['D', 'R'])]

        # Çoğunluk oyunu bulmak için parti bazında grupla
        party_votes = rd_df.groupby('party')['vote'].agg(lambda x: x.value_counts().index[0])

        # Demokratlar ve Cumhuriyetçiler için çoğunluk oyunu al
        dem_majority_vote = party_votes.get('D', None)
        rep_majority_vote = party_votes.get('R', None)

        if dem_majority_vote is None or rep_majority_vote is None:
            return pd.DataFrame({
                "Agreement with": ["Democrats", "Republicans"],
                "Democrats": [0, 0],
                "Republicans": [0, 0]
            }).set_index("Agreement with")

        # Partiler arası uyumları say
        dem_with_dem = sum((rd_df['party'] == 'D') & (rd_df['vote'] == dem_majority_vote))
        dem_with_rep = sum((rd_df['party'] == 'D') & (rd_df['vote'] == rep_majority_vote))
        rep_with_dem = sum((rd_df['party'] == 'R') & (rd_df['vote'] == dem_majority_vote))
        rep_with_rep = sum((rd_df['party'] == 'R') & (rd_df['vote'] == rep_majority_vote))

        # 2x2 tabloyu oluştur ve döndür
        agreement_table = pd.DataFrame({
            "Agreement with": ["Democrats", "Republicans"],
            "Democrats": [dem_with_dem, dem_with_rep],
            "Republicans": [rep_with_dem, rep_with_rep]
        }).set_index("Agreement with")

        return agreement_table

    except Exception as e:
        print(f"Error creating agreement table for {year}: {e}")
        return pd.DataFrame({
            "Agreement with": ["Democrats", "Republicans"],
            "Democrats": [0, 0],
            "Republicans": [0, 0]
        }).set_index("Agreement with")


def calculate_legislator_similarity(legislator1, legislator2):
    """
    Calculate voting similarity percentage between two legislators

    Args:
        legislator1 (str): Name of first legislator
        legislator2 (str): Name of second legislator

    Returns:
        float: Percentage of votes where legislators voted the same way
    """
    if 'combined_df' not in globals():
        print("Combined dataset not available, please run the main script first")
        return 0.0

    df = globals()['combined_df']

    # Filter data for the two legislators
    leg1_data = df[df['name'] == legislator1]
    leg2_data = df[df['name'] == legislator2]

    if len(leg1_data) == 0 or len(leg2_data) == 0:
        return 0.0

    # Find years when both legislators were present
    leg1_years = set(leg1_data['year'].unique())
    leg2_years = set(leg2_data['year'].unique())
    common_years = leg1_years.intersection(leg2_years)

    total_common_sessions = len(common_years)
    if total_common_sessions == 0:
        return 0.0

    # Count how many times they voted the same way
    same_votes = 0
    for year in common_years:
        leg1_vote = leg1_data[leg1_data['year'] == year]['vote'].iloc[0]
        leg2_vote = leg2_data[leg2_data['year'] == year]['vote'].iloc[0]

        if leg1_vote == leg2_vote:
            same_votes += 1

    # Return percentage of agreement
    return (same_votes / total_common_sessions) * 100


def experiment(X_test, y_test, y_pred):
    """
    Evaluate clustering results using various metrics

    Args:
        X_test: Feature matrix
        y_test: True labels
        y_pred: Predicted labels

    Returns:
        dict: Dictionary of evaluation metrics
    """
    return {
        'rand': rand_score(y_test, y_pred),
        'mutual info': adjusted_mutual_info_score(y_test, y_pred),
        'silhouette score labels': silhouette_score(X_test, y_test),
        'silhouette score pred': silhouette_score(X_test, y_pred)
    }


def perform_legislator_clustering():
    """
    Perform hierarchical clustering on legislators based on voting similarity
    across all years (2010-2024) and evaluate clustering quality
    """
    if 'combined_df' not in globals():
        print("Combined dataset not available, please run the main script first")
        return

    # Extract unique legislators
    df = globals()['combined_df']

    # Use all years instead of just the last 4
    # No filtering by recent years

    # Get unique legislators who voted in these years
    legislators = df['name'].unique().tolist()

    print(f"Calculating similarity matrix for {len(legislators)} legislators...")

    # Create similarity matrix
    n = len(legislators)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                similarity_matrix[i, j] = 100  # Same legislator has 100% similarity
            else:
                similarity_matrix[i, j] = calculate_legislator_similarity(
                    legislators[i], legislators[j])

    # Convert similarity to distance
    distance_matrix = 100 - similarity_matrix

    # Perform hierarchical clustering
    agg = AgglomerativeClustering(
        n_clusters=3,
        metric='precomputed',
        linkage='complete'
    )

    # Fit the clustering model
    clusters = agg.fit_predict(distance_matrix)

    # Create a DataFrame with results
    cluster_df = pd.DataFrame({
        'Legislator': legislators,
        'Cluster': clusters
    })

    # Add party information
    party_info = {}
    for leg in legislators:
        leg_data = df[df['name'] == leg]
        if not leg_data.empty:
            party = leg_data['party'].value_counts().index[0]
            party_info[leg] = party

    cluster_df['Party'] = cluster_df['Legislator'].map(party_info)

    # Print results
    print("\nClustering Results:")
    print(cluster_df)

    # Visualize the similarity matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(similarity_matrix,
                xticklabels=legislators,
                yticklabels=legislators,
                cmap='viridis')
    plt.title('Legislator Voting Similarity (%) - All Years 2010-2024')
    plt.tight_layout()
    plt.savefig('voting_data/legislator_similarity_heatmap_all_years.png')

    # Create a dendrogram
    from scipy.cluster.hierarchy import dendrogram, linkage

    plt.figure(figsize=(16, 10))

    # Convert the distance matrix to a condensed form
    condensed_dist = squareform(distance_matrix, checks=False)

    # Create linkage matrix
    Z = linkage(condensed_dist, method='complete')

    # Plot dendrogram
    dendrogram(
        Z,
        labels=legislators,
        orientation='right',
        leaf_font_size=8
    )
    plt.title('Hierarchical Clustering of Legislators - All Years 2010-2024')
    plt.xlabel('Distance')
    plt.tight_layout()
    plt.savefig('voting_data/legislator_dendrogram_all_years.png')

    # Evaluate clustering quality using party as ground truth
    # Convert parties to numeric labels for evaluation
    party_mapping = {'R': 0, 'D': 1}
    cluster_df['PartyNumeric'] = cluster_df['Party'].map(party_mapping)

    # Filter for only R and D legislators for evaluation
    eval_df = cluster_df[cluster_df['Party'].isin(['R', 'D'])]

    if len(eval_df) > 0:
        # For silhouette score, we need features, so we'll use PCA to reduce distance matrix
        # to 2D for visualization and evaluation
        pca = PCA(n_components=2)

        # We use the subset of the distance matrix for legislators in eval_df
        eval_legislators = eval_df['Legislator'].tolist()
        eval_indices = [legislators.index(leg) for leg in eval_legislators]
        eval_distance_matrix = distance_matrix[np.ix_(eval_indices, eval_indices)]

        X_pca = pca.fit_transform(eval_distance_matrix)

        # Get cluster assignments and party labels
        y_pred = eval_df['Cluster'].values
        y_true = eval_df['PartyNumeric'].values

        # Evaluate clustering
        print("\nClustering Evaluation (using party as ground truth):")
        results = experiment(X_pca, y_true, y_pred)
        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")

        # Plot the clusters in 2D space
        plt.figure(figsize=(10, 8))

        # Plot by predicted cluster
        plt.subplot(1, 2, 1)
        for cluster in np.unique(y_pred):
            mask = y_pred == cluster
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=f'Cluster {cluster}', alpha=0.7)
        plt.title('Legislators by Predicted Cluster - All Years 2010-2024')
        plt.legend()

        # Plot by actual party
        plt.subplot(1, 2, 2)
        party_names = {0: 'Republican', 1: 'Democrat'}
        for party in np.unique(y_true):
            mask = y_true == party
            plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=party_names[party], alpha=0.7)
        plt.title('Legislators by Party - All Years 2010-2024')
        plt.legend()

        plt.tight_layout()
        plt.savefig('voting_data/cluster_evaluation_all_years.png')

    return cluster_df


def analyze_house_polarization():
    """
    Analyzes the polarization in the House of Representatives using chi-square tests
    on voting data from 2010-2024, focusing on p-values for statistical significance.
    """
    if 'combined_df' not in globals():
        print("Combined dataset not available, please run the main script first")
        return

    df = globals()['combined_df']
    years = sorted(df['year'].unique())

    # Store results for each year
    results = []

    print("\n=== POLARIZATION ANALYSIS: HOUSE OF REPRESENTATIVES (2010-2024) ===")
    print("\nChi-Square Analysis of Party-Vote Association by Year")
    print("-" * 80)
    print(f"{'Year':<6} {'Chi-Square':<12} {'p-value':<12} {'DoF':<6} {'Statistical Significance':<25}")
    print("-" * 80)

    for year in years:
        year_data = df[df['year'] == year]

        # Filter for just Republicans and Democrats
        rd_data = year_data[year_data['party'].isin(['R', 'D'])]

        # Create contingency table: rows=party, columns=vote
        # Remove 'Not Voting' as it's not a partisan position
        votes_to_include = [vote for vote in rd_data['vote'].unique()
                            if vote != 'Not Voting']

        filtered_data = rd_data[rd_data['vote'].isin(votes_to_include)]

        # Skip years with insufficient data
        if len(filtered_data) < 10:
            continue

        # Create the contingency table (Democrats vs Republicans voting patterns)
        cont_table = pd.crosstab(filtered_data['party'], filtered_data['vote'])

        # Calculate chi-square statistics
        chi2, p, dof, expected = chi2_contingency(cont_table)

        # Interpret the results based on p-value
        if p < 0.01:
            significance = "Highly significant (p<0.01)"
        elif p < 0.05:
            significance = "Significant (p<0.05)"
        else:
            significance = "Not significant (p≥0.05)"

        # Store results
        results.append({
            'Year': year,
            'Chi-Square': chi2,
            'p-value': p,
            'DoF': dof,
            'Significance': significance
        })

        # Print results for this year
        print(f"{year:<6} {chi2:<12.2f} {p:<12.6f} {dof:<6} {significance:<25}")

    # Create a DataFrame for plotting
    results_df = pd.DataFrame(results)

    # Plot only p-values over time (no chi-square subplot)
    plt.figure(figsize=(12, 6))
    plt.plot(results_df['Year'], results_df['p-value'], marker='o', color='blue', linewidth=2)
    plt.axhline(y=0.05, color='r', linestyle='--', label='Significance threshold (p=0.05)')
    plt.fill_between(results_df['Year'], 0, 0.05, alpha=0.2, color='red',
                     label='Significant association (polarized voting)')
    plt.fill_between(results_df['Year'], 0.05, 1, alpha=0.2, color='gray',
                     label='Non-significant association (less polarized voting)')

    plt.title('Party-Vote Association Significance: House of Representatives (2010-2024)', fontsize=14)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('p-value', fontsize=12)
    plt.yscale('log')  # Log scale to better visualize p-values
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)

    # Add a trend line for p-values
    z_p = np.polyfit(results_df['Year'], results_df['p-value'], 1)
    p_trend = np.poly1d(z_p)
    plt.plot(results_df['Year'], p_trend(results_df['Year']), "g--", linewidth=2,
             label=f"p-value trend (slope: {z_p[0]:.6f})")
    plt.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig('voting_data/house_polarization_pvalue_trends.png')

    # Get trend for chi-square (for interpretation, even though not plotted)
    z = np.polyfit(results_df['Year'], results_df['Chi-Square'], 1)

    # Interpret overall trend
    print("\nInterpreting p-values in the Context of Political Polarization:")
    print("✅ p-value < 0.05 → Significant association exists between party and voting patterns")
    print("   - We can be 95% confident this relationship is not due to chance")
    print("   - Lower p-values indicate stronger evidence of partisan voting patterns")
    print("\n⚠️ p-value ≥ 0.05 → No significant association between party and voting patterns")
    print("   - The differences in voting may be due to chance")
    print("   - Higher p-values suggest more bipartisan voting behavior")

    # Determine overall trend based on p-values
    if z_p[0] < 0:
        print("\nPOLARIZATION TREND: INCREASING over the analyzed period")
        print(f"The p-values have decreased at a rate of {abs(z_p[0]):.6f} per year")
        print("Decreasing p-values indicate strengthening party-vote association")
        polarization_conclusion = "partisan division has grown"
    elif z_p[0] > 0:
        print("\nPOLARIZATION TREND: DECREASING over the analyzed period")
        print(f"The p-values have increased at a rate of {z_p[0]:.6f} per year")
        print("Increasing p-values indicate weakening party-vote association")
        polarization_conclusion = "partisan division has lessened"
    else:
        print("\nPOLARIZATION TREND: STABLE over the analyzed period")
        polarization_conclusion = "partisan division has remained stable"

    # Final conclusion
    significant_years = results_df[results_df['p-value'] < 0.05]
    percentage_significant = (len(significant_years) / len(results_df)) * 100

    print(f"\nOverall Conclusion:")
    print(f"- {percentage_significant:.1f}% of analyzed years show statistically significant party-vote association")
    print(f"- Based on the p-value trend, {polarization_conclusion} over the analyzed period")
    print(f"- This analysis covers roll call vote #71 across multiple years and Congresses")

    return results_df


if __name__ == '__main__':
    agreement_table = get_party_vote_agreement(2016)
    print(agreement_table)

    print(calculate_legislator_similarity('Gaetz', 'Ocasio-Cortez'))

    # Add the clustering analysis
    print("\n\n=== LEGISLATOR CLUSTERING ANALYSIS ===")
    clusters = perform_legislator_clustering()

    # Add polarization analysis
    print("\n\n=== ANALYZING HOUSE POLARIZATION TRENDS ===")
    polarization_results = analyze_house_polarization()
    plt.show()